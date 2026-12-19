from score import score,T
from pathlib import Path
import numpy as np
import time,ctypes as ct,json,csv
A=Path(__file__).resolve().parent;B=A/'bootstrap';S=A/'stats'
fn=ct.CDLL(str(A/'ap.so')).sample;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
rec=np.linspace(0,1,101)
rows=sorted(csv.DictReader(open(A/'tile_source.csv')),key=lambda r:int(r['tile_id']));cl=sorted({r['prefix'] for r in rows});idx=[cl.index(r['prefix']) for r in rows];shared=np.array([int(r['train_same_prefix'])>0 for r in rows]);w=np.load(A/'draws.npz')['counts'];wt=np.load(B/'draws_extra.npz')['tile'];assert len(cl)==567
Wd=np.ascontiguousarray(np.vstack([np.ones(874),shared,~shared,w[:,idx],wt]),np.uint8)
rng=np.random.default_rng(20261214);wv=rng.multinomial(548,np.full(548,1/548),size=2000).astype(np.uint8);np.savez_compressed(B/'draws_vis.npz',vis=wv)
Wv=np.ascontiguousarray(np.vstack([np.ones(548),wv]),np.uint8)
def run(tag,W,caps):
 meta=json.load(open(S/(tag+'.json')));z=dict(np.load(S/(tag+'.npz')));ng=z['ngt'];res={};assert len(z['imgs'])==W.shape[1]
 for cap in caps:
  X=np.empty((len(ng),len(W)))
  for k,row in enumerate(ng):
   g=np.ascontiguousarray(row,dtype=np.int32);a=np.ascontiguousarray(z[f'c{k+1}_{cap}'],dtype=np.uint16);assert a.shape[0]==2 and a[0].max(initial=0)<W.shape[1]
   fn(a.shape[1],*W.shape,*[v.ctypes.data for v in [a,g,W,rec,X[k]]])
  np.testing.assert_allclose(X[:,0],meta[str(cap)]['by_id'],rtol=0,atol=1e-8);res['ap'+str(cap)]=X.T
 np.savez_compressed(B/(tag+'.npz'),**res);print(time.strftime('%T'),tag,'ok',flush=True)
tag='d1s1_1152';score((tag,Path('dumps/sweep5/lae_d1_t1152.pkl'),T,None));run(tag,Wd,[100,300])
assert json.load(open(S/(tag+'.json')))['sha']==json.load(open(S/'r4_08.json'))['sha']
vs=[x for x in (A/'queue.txt').read_text().splitlines() if x.startswith('vis')];assert len(vs)==4
for t in vs:
 for _ in range(240):
  if (S/(t+'.json')).exists():break
  time.sleep(5)
 run(t,Wv,[100]);np.testing.assert_array_equal(np.load(S/(t+'.npz'))['imgs'],np.load(S/(vs[0]+'.npz'))['imgs'])
