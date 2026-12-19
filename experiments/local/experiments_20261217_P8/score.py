from base import *
import pickle,contextlib,io,ctypes as ct,itertools,collections
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
fn=ct.CDLL(str(D/'ap.so')).sample;fn.restype=None;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
rec=np.linspace(0,1,101)
def dets(s,u,k,imgs,out):
 if k in ['yolo','itc']:
  rows=read(out);c=collections.Counter(x['image_id'] for x in rows);assert [[im['id'],c[im['id']]] for im in imgs]==read(out.with_suffix('.coverage'));yield from rows
 else:
  with open(out,'rb') as f:ts=pickle.load(f)
  assert len(ts)==len(imgs)
  for x,im in zip(ts,imgs):
   assert x['img_id']==im['id'] and list(x['text'])==words and tuple(x['ori_shape'])==tuple(x['img_shape'])==(800,800) and P(x['img_path']).resolve()==folder(s,u)/im['file_name']
   a=x['pred_instances'];assert len({len(a[i]) for i in ['labels','scores','bboxes','label_names']})==1
   for (l,t,r,b),c,v,name in zip(*[np.asarray(a[i]).tolist() for i in ('bboxes','labels','scores')],a['label_names']):
    assert 0<=c<10 and name==words[c];yield dict(image_id=im['id'],category_id=c+1,bbox=[l,t,r-l,b-t],score=v)
def score(s,u,k,W):
 d=folder(s,u);gt=read(d/'val.json');imgs=gt['images'];n=len(imgs);ng=np.zeros((10,n),np.int32);X=np.empty((10,len(W)));ref=[];bycat=[[] for _ in words];cnt=np.zeros(n);bad=0
 for x in gt['annotations']:ng[x['category_id']-1,x['image_id']-1]+=1
 out=d/(k+('.pkl' if k in models[:2] else '.json'));ok=read(d/(k+'.ok'));assert ok['sha']==sha(out) and ok['gt']==sha(d/'val.json') and ok['weight']==read('audit.json')['weights'][models.index(k)] and ok['script']==sha('infer.py')
 for r in dets(s,u,k,imgs,out):
  assert 1<=r['image_id']<=n and np.isfinite(r['bbox']).all() and 0<=r['score']<=1;cnt[r['image_id']-1]+=1
  if min(r['bbox'][2:])<=0:bad+=1;continue
  bycat[r['category_id']-1].append(r)
 assert max(cnt)<=300
 for j,cat in enumerate(gt['categories']):
  with contextlib.redirect_stdout(io.StringIO()):
   a=COCO();a.dataset=dict(images=imgs,categories=[cat],annotations=[r for r in gt['annotations'] if r['category_id']==j+1]);a.createIndex();b=COCO()
   if bycat[j]:b=a.loadRes(bycat[j])
   else:b.dataset=dict(images=imgs,categories=[cat],annotations=[]);b.createIndex()
   ev=COCOeval(a,b,'bbox');p=ev.params;p.maxDets=[100];p.areaRng=p.areaRng[:1];p.areaRngLbl=['all'];ev.evaluate();ev.accumulate();v=ev.eval['precision'];assert (v>=0).all();ref.append(float(v.mean()*100))
   e=[x for x in ev.evalImgs if x];assert not any(x['gtIgnore'].any() or x['dtIgnore'].any() for x in e)
   z=np.argsort(-np.concatenate([x['dtScores'] for x in e]),kind='stable');idx=np.repeat([x['image_id']-1 for x in e],[len(x['dtScores']) for x in e]);hit=np.concatenate([x['dtMatches']>0 for x in e],axis=1)
   row=np.ascontiguousarray(np.vstack([idx,(hit*(1<<np.arange(10))[:,None]).sum(0)])[:,z],dtype='uint16')
   fn(row.shape[1],*W.shape,*[x.ctypes.data for x in [row,ng[j],W,rec,X[j]]])
 np.testing.assert_allclose(X[:,0],ref,rtol=0,atol=1e-8)
 print(time.time(),s,k,u,'boxes',sum(cnt),'invalid',bad,'diff',max(abs(X[:,0]-ref)),flush=True);return X.T

def run(s):
 assert s in ('val','test');test=s=='test';audit=read('audit.json');assert not audit['flags']
 if test:
  assert sha('lock.json')==P('lock.sha256').read_text().strip()
  for p,h in read('lock.json')['files'].items():assert sha(p)==h,p
 for p,h in audit['files'].items():assert sha(p)==h
 groups=np.array([x['group'] for x in read('images.json')[s]]);g,idx=np.unique(groups,return_inverse=True);W=np.ones((2001 if test else 1,len(idx)),dtype=np.uint8)
 if test:
  rng=np.random.Generator(np.random.PCG64(2026121708))
  for i in range(1,len(W)):W[i]=np.bincount(rng.integers(len(g),size=len(g)),minlength=len(g))[idx]
 mats={};files=['audit.json','PLAN.md','infer.py','score.py','base.py','launch.sh']
 for u in scales:
  d=folder(s,u);arr=[];files.append(d/'val.json')
  for k in models:
   path=d/(k+'.npz');ok=d/(k+'.ok');files.extend([path,ok]);assert ok.exists(),ok
   if not path.exists():np.savez_compressed(path,ap=score(s,u,k,W),src=sha(ok),weights=hashlib.sha256(W).hexdigest())
   v=np.load(path);assert str(v['src'])==sha(ok) and str(v['weights'])==hashlib.sha256(W).hexdigest();arr.append(v['ap'])
  mats[str(u)]=np.stack(arr,-1)
 name=s+'_ap.npz';np.savez_compressed(name,**mats,weights=W,groups=groups,words=words);files.append(name)
 if not test:
  lock=dict(models=models,decisions={},files={str(p):sha(p) for p in files});win=lambda a:(a>=a.max(-1,keepdims=True)-1e-10).argmax(-1)
  for m in [3,4]:
   default=int(win(mats['800'][0,:,:m].mean(0)))
   for u in scales:
    for k in range(1,11):
     q=np.array(list(itertools.combinations(range(10),k)));w=win(mats[str(u)][0,:,:m][q].mean(1));lock['decisions'][f'{m}_{u}_{k}']=dict(default=default,choices=w.tolist())
  lock['time']=time.time();save('lock.json',lock);P('lock.sha256').write_text(sha('lock.json'));print('LOCK',sha('lock.json'))
 else:save('complete.json',dict(files={str(p):sha(p) for p in files},lock=sha('lock.json'),time=time.time()))
if __name__=='__main__':run(sys.argv[1])
