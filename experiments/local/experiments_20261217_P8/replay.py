"""Independent CPU replay of detection streams, transformed GT and sampled weighted AP."""
from base import *
import pickle, contextlib, io, multiprocessing as mp
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def replay(job):
 s,u,k=job;d=folder(s,u);out=d/(k+('.pkl' if k in models[:2] else '.json'));ok=d/(k+'.ok')
 for _ in range(180):
  if ok.exists():break
  time.sleep(3)
 assert sha(out)==read(ok)['sha'];g=read(data/f'annotations/{s}.json');h=read(d/'val.json');t={}
 for im in g['images']:
  a,b=im['width'],im['height'];a1,b1=round(a*u/max(a,b)),round(b*u/max(a,b));t[im['id']]=(a1/a,b1/b,(800-a1)//2,(800-b1)//2)
  assert P(im['file_name']).stem==P(h['images'][im['id']-1]['file_name']).stem
 for x,y in zip(g['annotations'],h['annotations']):
  a,b,dx,dy=t[x['image_id']];l,v,w,z=x['bbox'];box=[l*a+dx,v*b+dy,w*a,z*b];assert box==y['bbox'] and all(x[i]==y[i] for i in ('id','image_id','category_id'));x.update(bbox=box,area=box[2]*box[3])
 if k in models[:2]:
  raw=pickle.loads(out.read_bytes());rows=[]
  for im in raw:
   v=im['pred_instances'];boxes=np.asarray(v['bboxes'],float).copy();boxes[:,2:]-=boxes[:,:2]
   rows.extend(dict(image_id=im['img_id'],bbox=b,score=float(sc),category_id=words.index(label)+1) for b,sc,label in zip(boxes.tolist(),v['scores'],v['label_names']))
 else:rows=read(out)
 rows=[x for x in rows if min(x['bbox'][2:])>0];assert all(1<=x['category_id']<=10 for x in rows)
 with contextlib.redirect_stdout(io.StringIO()):
  a=COCO();a.dataset=g;a.createIndex();b=a.loadRes(rows);e=COCOeval(a,b,'bbox');e.params.areaRng=[[0,1e10]];e.params.areaRngLbl=['all'];e.params.maxDets=[100];e.evaluate();e.accumulate()
 result={'0':(100*e.eval['precision'][:,:,:,0,0].mean((0,1))).tolist()}
 if s=='test':
  groups=[P(x['file_name']).name.split('_')[0] for x in g['images']];vals,idx=np.unique(groups,return_inverse=True);rng=np.random.default_rng(2026121708);n=len(groups)
  for i in range(1,2001):
   counts=np.bincount(rng.integers(len(vals),size=len(vals)),minlength=len(vals))[idx]
   if i not in (1,1000,2000):continue
   scores=[]
   for c in range(10):
    batch=[x for x in e.evalImgs[c*n:(c+1)*n] if x];ng=sum(counts[x['image_id']-1]*len(x['gtIds']) for x in batch)
    if ng==0:scores.append(None);continue
    sc=np.concatenate([x['dtScores'] for x in batch]);ordr=np.argsort(-sc,kind='stable');h=np.concatenate([x['dtMatches'] for x in batch],axis=1)>0;wt=np.concatenate([np.full(len(x['dtScores']),counts[x['image_id']-1]) for x in batch]);h=np.repeat(h[:,ordr],wt[ordr],axis=1)
    v=[]
    for tp in h.cumsum(1):
     pr=np.maximum.accumulate((tp/np.arange(1,len(tp)+1))[::-1])[::-1];v.extend(np.r_[pr,0][np.searchsorted(tp/ng,np.linspace(0,1,101))])
    scores.append(float(np.mean(v)*100))
   result[str(i)]=scores
 print('replayed',job,flush=True);return (f'{s}/{u}/{k}',result)
if __name__=='__main__':
 assert sha('lock.json')==P('lock.sha256').read_text().strip()
 with mp.Pool(4) as pool:save('replay.json',dict(pool.map(replay,[(s,u,k) for s in ('val','test') for u in scales for k in models])))
