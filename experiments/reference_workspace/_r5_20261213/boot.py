from pathlib import Path
import ctypes as ct, numpy as np, json,time,csv,sys
A=Path(__file__).resolve().parent;S=A/'stats';B=A/'bootstrap';B.mkdir(exist_ok=True)
fn=ct.CDLL(str(A/'ap.so')).sample;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
rec=np.linspace(0,1,101);rng=np.random.default_rng(20261213)
def multi(n):return rng.multinomial(n,np.full(n,1/n),size=2000).astype(np.uint8)
base=Path('../LAE-DINO/data/LAE-FOD/DOTAv2');names=lambda f:{i['id']:i['file_name'].split('_')[0] for i in json.load(open(base/f'DOTAv2_{f}.json'))['images']};n=names('val');tr=set(names('train').values());p=[n[i] for i in sorted(n)];cl=sorted(set(p));idx=np.array([cl.index(x) for x in p]);shared=np.array([x in tr for x in p]);assert shared.sum()==829
w=np.load(A/'draws.npz')['counts'];assert w.shape==(2000,567);wt=multi(874);wi=multi(586);np.savez_compressed(B/'draws_extra.npz',tile=wt,dior=wi)
weights={'d':np.ascontiguousarray(np.vstack([np.ones(874),shared,~shared,w[:,idx],wt]),np.uint8),'i':np.ascontiguousarray(np.vstack([np.ones(586),wi]),np.uint8)}
def run(tag):
 meta=json.load(open(S/(tag+'.json')));z=dict(np.load(S/(tag+'.npz')));d=tag.startswith('d');W=weights['d' if d else 'i'];assert list(z['imgs'])==list(range(W.shape[1]));ng=z['ngt'];res={}
 for cap in ([100,300] if d else [100]):
  X=np.empty((len(ng),len(W)))
  for k,row in enumerate(ng):
   g=np.ascontiguousarray(row,dtype=np.int32);a=np.ascontiguousarray(z[f'c{k+1}_{cap}'],dtype=np.uint16);assert a.shape[0]==2 and a[0].max(initial=0)<W.shape[1]
   fn(a.shape[1],*W.shape,*[v.ctypes.data for v in [a,g,W,rec,X[k]]])
  np.testing.assert_allclose(X[:,0],meta[str(cap)]['by_id'],rtol=0,atol=1e-8);res['ap'+str(cap)]=X.T
 np.savez_compressed(B/(tag+'.npz'),**res);print(time.strftime('%T'),tag,'ok',flush=True)
jobs=[f'd{d}s{s}_{z}' for d in range(2) for s in (1,2) for z in (640,800,1280)]+[t for t in (A/'queue.txt').read_text().splitlines() if not t.startswith('vis')]
for _ in range(1200):
 for t in jobs[:]:
  if (B/(t+'.npz')).exists():jobs.remove(t);continue
  if not (S/(t+'.json')).exists():continue
  run(t);jobs.remove(t)
 if not jobs:break
 time.sleep(5)
