from pathlib import Path
import json,hashlib,csv,itertools,math
import numpy as np
from collections import defaultdict
P=Path('../experiments_20261217_P1/results');E=Path('evidence');N=15504
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta=json.loads(Path('finished.json').read_bytes())
for f,h in meta['files'].items():assert sha(f)==h,f
for f,h in meta['p1'].items():assert sha(P/f)==h,f
assert sha('DESIGN.md')==Path('design.sha256').read_text().split()[0]
perms=np.load(E/'permutations.npy');rng=np.random.default_rng(2026121705)
for perm in perms:assert np.array_equal(perm,rng.permutation(586))
a=np.load(E/'choices.npz');S=a['support'];ap=a['ap400'];policy=a['policy'];T=a['tasks']
assert np.array_equal(T,list(itertools.combinations(range(20),5))) and policy.shape==(2001,2,N)
models=['lft','zs','yolo'];test=np.load(E/'test_ap.npy')
for m,model in enumerate(models):
    f='test/'+model+'400.score.npz';assert sha(P/f)==json.loads((P/'test/final.json').read_bytes())['files'][f];np.testing.assert_array_equal(np.load(P/f)['ap'][0],test[:,m])
score=test[T].mean(axis=1);delta=score-score[:,0,None];idx=np.arange(N)
rows=list(csv.DictReader(open(E/'rows.csv')));assert len(rows)==4002
G=defaultdict(list);eps=1e-10;dev=[]
for model in models:
    f='dev/'+model+'400.score.npz';assert sha(P/f)==json.loads((P/'dev/lock.json').read_bytes())['files'][f]
    with np.load(P/f) as x:dev.append({i:x[i] for i in x.files})
maxerr=0
def exact(c,src,include,ng):
    data=src[str(c+1)];match=data[1,include[data[0]]];tp=np.cumsum((match[None,:]>>np.arange(10)[:,None])&1,axis=1)
    pres=tp/np.arange(1,len(match)+1);p=np.maximum.accumulate(pres[:,::-1],axis=1)[:,::-1];r=np.linspace(0,1,101)
    return 100*np.array([np.r_[pr,0][np.searchsorted(t/ng,r)] for t,pr in zip(tp,p)]).mean()
for i,(rep,n) in enumerate([(-1,586)]+list(itertools.product(range(500),[50,100,200,400]))):
    include=np.ones(586,bool) if rep<0 else np.isin(np.arange(586),perms[rep,:n]);assert include.sum()==n
    assert np.array_equal(S[i],dev[0]['ngt'][:,include].sum(1));assert np.array_equal(np.isfinite(ap[i]).all(1),S[i]>0)
    if rep in (-1,0,249,499):
        for c in np.where(S[i]>0)[0]:
            for j,x in enumerate(dev):maxerr=max(maxerr,abs(ap[i,c,j]-exact(c,x,include,S[i,c])))
    ok=(S[i,T]>0).all(1);scores=ap[i][T].mean(1);w=(scores>=scores.max(1,keepdims=True)-eps).argmax(1)
    assert np.array_equal(w,policy[i,0]);assert np.all((policy[i,1]==0)|(policy[i,1]==w))
    for j,rule in enumerate(['Task-aware','Uncertainty-aware']):
        r=rows[2*i+j];assert (rep,n,rule)==(int(r['rep']),int(r['n']),r['rule']);d=delta[idx,policy[i,j]]
        assert (int(r['switch']),int(r['harm']),int(r['benefit']),int(r['covered']))==(np.count_nonzero(policy[i,j]),(d< -eps).sum(),(d>eps).sum(),ok.sum())
        assert abs(float(r['mean_gain'])-d.mean())<1e-10 and abs(float(r['supported_gain'])-d[ok].mean())<1e-10
        G[n,rule].append([float(r[k]) for k in ('mean_gain','supported_gain','switch','harm','covered','eligible','benefit','loss1','gain1','global800','world','classes')])
assert maxerr<1e-8
out=[];paired=[]
for n in [50,100,200,400,586]:
    gains=[]
    for rule in ['Task-aware','Uncertainty-aware']:
        g,s,w,h,c,v,b,l,p,x,y,k=np.array(G[n,rule]).T;gains.append(g)
        row=dict(n=n,rule=rule,reps=len(g),covered=c.mean()/N,eligible=v.mean()/N,switch=w.mean()/N,harm_all=h.mean()/N,harm_switched=h.sum()/w.sum() if w.sum() else None,switched_gain=g.sum()*N/w.sum() if w.sum() else None,positive_all=b.mean()/N,loss1=l.mean()/N,gain1=p.mean()/N,gain=g.mean(),q025=np.quantile(g,.025) if n<586 else None,q975=np.quantile(g,.975) if n<586 else None,supported_gain=s.mean(),neg_reps=int((g< -eps).sum()),pos_reps=int((g>eps).sum()),zero_switch_reps=int((w==0).sum()),world_switches=int(y.sum()),global_available=int((x>=0).sum()),global_changed=int((x>0).sum()),mean_classes=k.mean())
        out.append(row);print(n,rule,{a:round(float(row[a]),6) for a in ['covered','eligible','switch','harm_switched','gain','supported_gain','neg_reps','pos_reps','zero_switch_reps','global_changed','global_available','world_switches'] if row[a]!=None})
    d=gains[1]-gains[0];paired.append(dict(n=n,diff=d.mean(),q025=np.quantile(d,.025) if n<586 else None,q975=np.quantile(d,.975) if n<586 else None,better=int((d>eps).sum()),worse=int((d< -eps).sum())))
for file,table in [('summary.csv',out),('paired.csv',paired)]:
    with open(file,'w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(table[0]));wr.writeheader();wr.writerows(table)
Path('verification.json').write_text(json.dumps(dict(max_ap_error=maxerr,point_ap_audits=13,task_policy_rows=policy.size,verified_inputs=meta['p1'],hashes={k:sha(k) for k in ['summary.csv','paired.csv','finished.json']}),indent=2));print('PASS',maxerr)
