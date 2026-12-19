from pathlib import Path
import json,hashlib,csv,io,contextlib,pickle,numpy as np,collections,concurrent.futures,sys,traceback,importlib.metadata
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
A=Path(__file__).resolve().parent
D=Path('../LAE-DINO/data/LAE-FOD')
T=D/'DOTAv2/DOTAv2_val.json'; V=A/'vis/annotations/val.json'; I=D/'DIOR/DIOR_val.json'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def score(row):
 tag,fn,ann,ref=row;out=A/'stats'/(tag+'.json'); print('start',tag,flush=True)
 with contextlib.redirect_stdout(io.StringIO()):gt=COCO(str(ann))
 assert len(gt.anns)==len(gt.dataset['annotations']) and min(gt.anns)>=0
 adjust=int(min(gt.anns)==0)
 for g in gt.dataset['annotations']:g['id']+=adjust
 with contextlib.redirect_stdout(io.StringIO()):gt.createIndex()
 info=dict(tag=tag,file=str(fn),ann=str(ann),sha=sha(fn),gtsha=sha(ann),gt_shift=adjust,images=len(gt.imgs),gt=len(gt.anns),evaluator=importlib.metadata.version('pycocotools'),ignore=sum(bool(g.get('ignore')) for g in gt.anns.values()),crowd=sum(bool(g.get('iscrowd')) for g in gt.anns.values()))
 if ref:assert (info['sha'],info['gtsha'])==(ref['prediction_sha256'],ref['gt_sha256'])
 if str(fn).endswith('.json'):
  det=json.load(open(fn));assert all(x['image_id'] in gt.imgs and x['category_id'] in gt.cats for x in det)
 else:
  data=pickle.loads(Path(fn).read_bytes()); assert len(data)==len(gt.imgs) and set(x['img_id'] for x in data)==set(gt.imgs)
  det=[];bad=0;shapes=collections.Counter();meta=A/'cfg'/(tag+'.json');m=json.load(open(meta)) if meta.exists() else {};ids=m.get('ids',sorted(gt.cats)); words=m.get('text',[gt.cats[c]['name'] for c in ids]);info.update(ids=ids,text=words)
  for x in data:
   i=int(x['img_id']); pr=x['pred_instances']; shapes[str(tuple(x.get('img_shape',())))]+=1
   if not ref:
    assert list(x['text'])==words and Path(x['img_path']).name==Path(gt.imgs[i]['file_name']).name
    assert tuple(x['ori_shape'])[:2]==(gt.imgs[i]['height'],gt.imgs[i]['width'])
    if ann!=V:assert tuple(x['img_shape'])==(int(tag.split('_')[-1]),)*2
   for j,(b,c,s) in enumerate(zip(*[np.asarray(pr[k]).tolist() for k in ('bboxes','labels','scores')])):
    if 'label_names' in pr:assert pr['label_names'][j]==words[c],(pr['label_names'][j],words[c])
    l,t,r,b=b
    if r<=l or b<=t:bad+=1;continue
    det.append(dict(image_id=i,category_id=ids[c],bbox=[l,t,r-l,b-t],score=s))
  info.update(invalid=bad,shapes=shapes)
 pairs=collections.Counter((x['image_id'],x['category_id']) for x in det);cnt=collections.Counter(x['image_id'] for x in det);cats=sorted(gt.cats)
 info.update(n=len(det),represented=len(cnt),max_export=max(cnt.values()),at300=sum(i==300 for i in cnt.values()),over100=sum(i>100 for i in pairs.values()),candidates=[sum(pairs[i,c] for i in gt.imgs) for c in cats],dense=[sum(pairs[i,c]>100 for i in gt.imgs) for c in cats])
 with contextlib.redirect_stdout(io.StringIO()):
  ev=COCOeval(gt,gt.loadRes(det),'bbox');ev.params.maxDets=[100,300];ev.params.areaRng=ev.params.areaRng[:1];ev.params.areaRngLbl=['all'];ev.evaluate();ev.accumulate()
 for u,cap in enumerate([100,300]):
  p=ev.eval['precision'][:,:,:,0,u];rec=ev.eval['recall'][:,:,0,u]; avg=lambda a:float(a[a>=0].mean()*100) if (a>=0).any() else None
  vals=[avg(v) for v in p.transpose(2,0,1)];info[str(cap)]=dict(ap=avg(p),ap50=avg(p[0]),by_id=vals,ar=[avg(v) for v in rec.T])
  if ref and ref['AP'+str(cap)]:info['diff'+str(cap)]=avg(p)-float(ref['AP'+str(cap)])
 if not ref and not str(fn).endswith('.json'):
  order=sorted(gt.imgs);idx={i:j for j,i in enumerate(order)};mat={'imgs':order,'ngt':np.array([[len([g for g in gt.imgToAnns[i] if g['category_id']==c]) for i in order] for c in cats])}
  for c in cats:
   e=[x for x in ev.evalImgs if x and x['category_id']==c];assert all(not x['gtIgnore'].any() and not x['dtIgnore'].any() for x in e)
   for cap in (100,300):
    if cap==300 and ann!=T:continue
    z=np.argsort(-np.concatenate([x['dtScores'][:cap] for x in e]),kind='stable');cid=np.repeat([idx[x['image_id']] for x in e],[min(cap,len(x['dtScores'])) for x in e]);ok=np.concatenate([x['dtMatches'][:,:cap]>0 for x in e],axis=1)
    mat[f'c{c}_{cap}']=np.vstack([cid,(ok*(1<<np.arange(10))[:,None]).sum(0)])[:,z].astype('uint16')
  np.savez_compressed(A/'stats'/(tag+'.npz'),**mat)
 out.write_text(json.dumps(info));print('done',tag,info['100']['ap'],info['300']['ap'],info.get('diff100'),flush=True)
def safe(r):
 try:score(r)
 except Exception:print('FAILED',r[0],traceback.format_exc(),flush=True)
if __name__=='__main__':
 jobs=[(f'y{a}_{s}',Path(f'../yolo_world_runs/y{a}/pred_{s}.json'),T,None) for a in [800,1152] for s in [800,1024,1280]]+[(f'r4_{j:02d}',r['file'],Path(r['gt']),r) for j,r in enumerate(csv.DictReader(open(A/'prediction_registry.csv')))]
 with concurrent.futures.ProcessPoolExecutor(6) as p:list(p.map(safe,jobs))
