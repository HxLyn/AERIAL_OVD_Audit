"""Independent local replay of OpenRSD point AP, P1B Dev selections and test policy gains."""
import numpy as np, csv, json,hashlib,itertools
from pathlib import Path as P
root=P('results');old=P('../experiments_20261217_P1/results');design=json.loads(P('../experiments_20261215_R9_DIOR/design.json').read_bytes());lock=json.loads((root/'dev/openrsd.lock.json').read_bytes());names=lock['names'];N=15504;eps=1e-10
assert hashlib.sha256((root/'dev/openrsd.lock.json').read_bytes()).hexdigest()==(root/'dev/openrsd.lock.sha256').read_text().strip()
assert hashlib.sha256((old/'test/final.json').read_bytes()).hexdigest()=='6787f1ffd1e0816562e859e62bfad253fbc15e3a432717b267bf35322ccef48f'
ix=np.array(list(itertools.combinations(range(20),5)))
def win(x):return (x>=x.max(-1,keepdims=True)-eps).argmax(-1)
def replay(data):
 gs=data['ngt'].sum(1);rows=[]
 for i in range(20):
  ok=data[str(i+1)][1];prs=[]
  for th in range(10):
   tp=np.cumsum((ok>>th)&1,dtype=float);pr=tp/np.arange(1,len(tp)+1);pr=np.r_[np.maximum.accumulate(pr[::-1])[::-1],0.];prs.append(pr[np.searchsorted(tp/gs[i],np.linspace(0,1,101))].mean()*100)
  rows.append(prs)
 return np.array(rows)
report={};out=[]
for s in ('dev','test'):
 for u in (800,560,400):
  tag='openrsd'+str(u);p=root/s/(tag+'.score.npz')
  if not p.exists():continue
  info=json.loads(p.with_suffix('.json').read_bytes());raw=json.loads((root/s/(tag+'.ok')).read_bytes());words=raw['words'];assert len(raw['covered'])==info['images'] and [v[0] for v in raw['covered']]==list(range(info['images']))
  data=np.load(p);ap=replay(data);err=float(abs(ap.mean(1)-data['ap'][0]).max());assert err<1e-8
  arr=[]
  for k in ['lft','zs','yolo']:
   f=old/s/f'{k}{u}.score.npz';d=json.loads(f.with_suffix('.json').read_bytes());assert d['gt']==info['gt'] and hashlib.sha256(f.read_bytes()).hexdigest()==d['npz'];arr.append(np.load(f)['ap'])
  A=np.stack(arr+[data['ap']],axis=2);M=A[0];tasks=M[ix].mean(1);w=win(tasks);d=lock['scales'][str(u)];choice=np.array(d['choices'][:N]);g=lock['global'];counts=np.bincount(w,minlength=4)
  r=dict(AP50=ap[:,0].mean().item(),replay_err=err,mAP=M.mean(0).tolist(),winners=counts.tolist(),openrsd_chosen=int((choice==3).sum()))
  if s=='dev':assert np.array_equal(choice,w) and counts.tolist()==d['counts']
  if s=='test':
   a=json.loads((root/s/f'open_analysis{u}.json').read_bytes());assert a['lock']==hashlib.sha256((root/'dev/openrsd.lock.json').read_bytes()).hexdigest()
   values=np.zeros(len(A))
   for c in range(4):
    j=ix[choice==c].flatten();values+=(A[:,:,c]-A[:,:,g])@np.bincount(j,minlength=20)/(N*5)
   result=a['task_vs_global'];np.testing.assert_allclose([values[0],values[2002]],[result['full'],result['screened']],atol=1e-9,rtol=0)
   for sl,k in [(slice(1,2001),'ci'),(slice(2003,None),'screened_ci')]:np.testing.assert_allclose(np.percentile(values[sl],[2.5,97.5]),result[k],atol=1e-9,rtol=0)
   r['gain']=result
  for i,name in enumerate(words):out.append([s,u,i+1,name,*M[i],ap[i,0],names[win(M[i])]])
  report[s+str(u)]=r;print(s,u,r)
with (root/'open_per_class.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['split','content','category_id','category',*names,'OpenRSD_AP50','best']);wr.writerows(out)
(root/'open_local_replay.json').write_text(json.dumps(report,indent=2))
