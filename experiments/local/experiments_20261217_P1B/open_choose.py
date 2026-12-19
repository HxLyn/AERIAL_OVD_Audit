from itc import *
from itertools import combinations
import csv
D=read('design.json');N=15504;qs=list(combinations(range(1,21),5))+[x[2] for x in D['tasks']];assert len(qs)==N+8
Q=np.array([[float(i in q)/len(q) for i in range(1,21)] for q in qs]);ks=['lft','zs','yolo','openrsd'];names=D['models_tie_order']+['OpenRSD'];j=np.arange(len(qs))
def win(x):return (x>=x.max(-1,keepdims=True)-D['tie_epsilon_ap']).argmax(-1)
def load(s,u):
 ref=sealed('dev/lock.json' if s=='dev' else 'test/final.json')['files'];a=[]
 for k in ks:
  rel=f'{s}/{k}{u}.score.json';p=(old if k!='openrsd' else root)/rel;x=read(p);z=p.with_suffix('.npz');assert x['npz']==sha(z)
  if k=='openrsd':assert sha(root/s/f'openrsd{u}.json')==x['pred'] and x['invalid']==0 and x['gt']==gt
  else:
   assert sha(p)==ref[rel] and sha(z)==ref[str(P(rel).with_suffix('.npz'))];gt=x['gt']
  A=np.load(z)['ap'];np.testing.assert_allclose(A[0],x['ap'],atol=1e-8,rtol=0);a.append(A)
 return np.stack(a,axis=-1)
def count(w):return np.bincount(w[:N],minlength=4).tolist()
def devlock():
 d=dict(at=now(),names=names,eligible=False,scales={},plan=sha('OPEN_PLAN.md'),openrsd=sha('openrsd.py'),decision=sha(__file__),score=sha('open_score.py'))
 for u in scales:
  a=load('dev',u)[0];t=Q@a;w=win(t);m=a.mean(0)
  if u==800:g=int(win(m));d['global']=g
  d['eligible']|=bool(count(w)[3]);record=dict(mean=m.tolist(),counts=count(w),class_wins=count(win(a)),openrsd_classes=[words[i] for i in np.where(win(a)==3)[0]],named=w[N:].tolist(),gain=float((t[j,w]-t[:,g])[:N].mean()),openrsd_gain_over_previous=float((t.max(1)-t[:,:3].max(1))[:N].mean()),choices=w.tolist(),npz=sha(f'dev/openrsd{u}.score.npz'))
  print(u,{k:v for k,v in record.items() if k!='choices'});d['scales'][str(u)]=record
 store('dev/openrsd.lock.json',d);P('dev/openrsd.lock.sha256').write_text(sha('dev/openrsd.lock.json'))
if __name__=='__main__':devlock()
