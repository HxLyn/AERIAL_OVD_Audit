"""Verify numerical contrasts from saved AP. Row zero is the point estimate."""
import itertools, csv, json, hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
d=root/'evidence'
def read(s):return json.loads((d/s).read_bytes())
def est(x):
    assert x.shape==(2001,) and np.isfinite(x).all()
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def check(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
a=np.load(d/'paired_ap.npz')
ref=read('without_yolo.json')
assert hashlib.sha256((d/'paired_ap.npz').read_bytes()).hexdigest()==ref['source_sha256']
q=np.array(list(itertools.combinations(range(20),5)))
Q=np.eye(20)[q].mean(axis=1)
report={}
for side in ['400','800']:
    x=a['test'+side]
    dev=Q@a['dev'+side][0]
    base=a['dev800'][0].mean(0)
    def pick(u,p):
        z=u[...,p]
        return np.asarray(p)[np.argmax(z>=z.max(axis=-1,keepdims=True)-1e-10,axis=-1)]
    out={}
    for n,p in [(2,[0,1]),(3,[0,1,3]),(4,[0,1,3,4])]:
        default=pick(base,p)
        choice=pick(dev,p)
        for w in (2,5):
            aug=p[:2]+[w]+p[2:]
            assert pick(base,aug)==default and np.array_equal(pick(dev,aug),choice)
        pred=Q@x[0]
        realized=pred[np.arange(len(Q)),choice]
        gain=realized-pred[:,default]
        policy=(x*(Q.T@np.eye(6)[choice]/len(q))).sum(axis=(1,2))
        fixed=x.mean(1)[:,default]
        interval=est(policy-fixed)
        check(gain.mean(),interval[0])
        counts=[int((choice==i).sum()) for i in p]
        losses=int((gain < -1e-10).sum())
        switches=int((choice!=default).sum())
        key=f'{n}_{side}'
        report[key]=dict(selected=counts,policy=policy[0],fixed=fixed[0],gain=interval,losses=losses,switches=switches,opportunity=float(pred[:,p].max(1).mean()-fixed[0]),regret=float(pred[:,p].max(1).mean()-policy[0]))
        out[n]=policy
        if n==2:continue
        r=ref['results'][key]
        check(counts,r['selected_counts'])
        check([fixed[0],policy[0],*interval],[r['fixed_AP'],r['policy_AP'],r['gain'],*r['ci95']])
    report['contrasts_'+side]=dict(fixed_ota_minus_lft=est(x.mean(1)[:,4]-x.mean(1)[:,0]),policy_change=est(out[4]-out[3]),policy_vs_lft=est(out[4]-x.mean(1)[:,0]),world_L_minus_S=est(x.mean(1)[:,2]-x.mean(1)[:,5]))
    report['ap_'+side]=[a['dev'+side][0].mean(0).tolist(),x[0].mean(0).tolist()]
v=np.load(d/'test_scores.npz')['400'].mean(axis=1)
np.testing.assert_allclose(v[0,2:], [1.72060386,3.20236404])
report['vis_signed']=est(v[:,3]-v[:,2])
report['vis_best']=est(v.max(1)-v[:,2])
report['vis_dev']=[float(z['dev']) for z in csv.DictReader((d/'changes.csv').open()) if z['scale']=='400' and z['pool']=='4' and z['k']=='5']
assert len(report['vis_dev'])==4
z=read('short_query_results.json')
full=[];short=[];delta=[];transfer=[];ids=[]
for k,t in z['groups'].items():
    i,j=[np.argmax(t['dev'][name+'_dev']) for name in ('full','short')]
    assert j==0
    ids.extend(t['dev']['ids'])
    full.append(t['full_ap'][0]);short.append(t['short_ap'][0])
    delta.append(t['short_ap'][0]-t['full_ap'][i])
    transfer.append(t['short_ap'][i]-t['short_ap'][0])
assert sorted(ids)==list(range(1,21))
check(np.mean(delta),z['mean']['selected_prompt_difference']['point'])
check(np.mean(transfer),z['mean']['full_choice_on_short']['point'])
report['fixed_prompt']=[np.mean(full),np.mean(short),np.mean(short)-np.mean(full)]
for mode in ['4_native400','4_lowres800']:
    c=np.array(read('dev_lock.json')['decisions'][mode]['chosen'])
    r=read('geometry_results.json')['results'][mode]
    assert len(c)==15504 and 2 not in c and (c!=0).sum()==r['switches']
    report[mode]=r
replay=read('reproduction_clean_validation.json')
assert replay['returncode']==0 and 'VERIFIED' in replay['stdout']
(root/'verified.json').write_text(json.dumps(report,indent=2))
