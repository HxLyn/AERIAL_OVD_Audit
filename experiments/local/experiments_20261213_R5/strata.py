"""Recompute AP on matched/unmatched validation tiles, retaining original category IDs."""
from score import *
import glob
rows=list(csv.DictReader(open(A/'pixel_coverage.csv'))); src=list(csv.DictReader(open(A/'tile_source.csv')))
pixels={int(r['id']):r for r in rows}; tiles={int(r['tile_id']):r for r in src}
assert pixels.keys()==tiles.keys()==set(range(874))
for i,t in tiles.items():
 assert pixels[i]['file']==t['basename'] and pixels[i]['pairs']==t['translated_train_matches']
 assert int(t['exact_cross_file'])==0 and (int(t['train_same_prefix']) or not int(pixels[i]['pairs']))
for k in ['base','scale1024']:
 for suff,seed in [('20261030',20261030),('s2_20261106',20261031)]:
  f,=Path(f'work_dirs/dota_{k}_32ep_gdino_{suff}/s0').glob('*.py');text=f.read_text();assert 'processed_DOTAv2_train.json' in text and 'seed='+str(seed) in text;print(f,sha(f),seed,flush=True)
parts={}
for key,hit in [('prefix',lambda i:int(tiles[i]['train_same_prefix'])),('pixel',lambda i:int(pixels[i]['pairs'])),('box',lambda i:int(pixels[i]['same_class_box']))]:
 for positive in [True,False]:
  ids=[i for i in sorted(tiles) if bool(hit(i))==positive];parts[key+('_found' if positive else '_not_found')]=ids
with contextlib.redirect_stdout(io.StringIO()):gt=COCO(str(T))
for x in gt.dataset['annotations']:x['id']+=1
with contextlib.redirect_stdout(io.StringIO()):gt.createIndex()
support={}
for k,ids in parts.items():
 counts=np.array([[len([g for g in gt.imgToAnns[i] if g['category_id']==c]) for i in ids] for c in range(1,19)])
 support[k]=dict(n=len(ids),prefixes=len(set(tiles[i]['prefix'] for i in ids)),gt=int(counts.sum()),gt_counts=counts.sum(1).tolist(),tiles=(counts>0).sum(1).tolist(),same_box=sum(int(pixels[i]['same_class_box']) for i in ids))
print(support,flush=True);(A/'support.json').write_text(json.dumps(support,indent=2))
def one(tag):
 det=[];raw=pickle.loads((A/'raw'/(tag+'.pkl')).read_bytes());bc=dict(np.load(A/'bootstrap'/(tag+'.npz')))
 for x in raw:
  pr=x['pred_instances']
  for (x0,y0,x1,y1),s,c in zip(*[np.asarray(pr[k]).tolist() for k in ['bboxes','scores','labels']]):
   assert x0<x1 and y0<y1;det.append(dict(image_id=x['img_id'],category_id=c+1,score=s,bbox=[x0,y0,x1-x0,y1-y0]))
 res={};del raw
 with contextlib.redirect_stdout(io.StringIO()):
  e=COCOeval(gt,gt.loadRes(det),'bbox');e.params.maxDets=[100,300];e.params.areaRng=e.params.areaRng[:1];e.params.areaRngLbl=['all'];e.evaluate();original=e.evalImgs
  for pos,(k,ids) in enumerate(parts.items()):
   keep=set(ids);e.evalImgs=[r if r and int(r['image_id']) in keep else None for r in original];e.accumulate();res[k]={}
   for j,c in enumerate([100,300]):
    v=[float(a.mean()*100) if a.min()>=0 else None for a in e.eval['precision'][:,:,:,0,j].transpose(2,0,1)];res[k][c]=v
    assert [a is not None for a in v]==[a>0 for a in support[k]['gt_counts']]
    if pos<2:np.testing.assert_allclose(np.asarray(v,float),bc[f'ap{c}'][1+pos],rtol=0,atol=1e-8,equal_nan=True)
 (A/'strata'/(tag+'.json')).write_text(json.dumps(res));print(tag,'ok',flush=True)
if __name__=='__main__':
 (A/'strata').mkdir(exist_ok=True)
 with concurrent.futures.ProcessPoolExecutor(4) as pool:list(pool.map(one,sorted(p.stem for p in (A/'raw').glob('d*s*.pkl'))))
