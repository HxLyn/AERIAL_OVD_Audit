from pathlib import Path
import numpy as np, json, hashlib, csv, sys, time, os, pickle, importlib.metadata
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
R=Path('../_r6_20261213'); out=Path('area');out.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
tag=sys.argv[1]; side=int(tag.split('_')[1]); meta=json.loads((R/f'stats/{tag}.json').read_bytes()); raw=R/f'raw/{tag}.pkl'; gt=R/'val.json'
assert sha(raw)==meta['sha'] and sha(gt)==meta['gtsha'] and not os.getenv('CUDA_VISIBLE_DEVICES')
print(time.ctime(),tag,'hashes ok',np.__version__,importlib.metadata.version('pycocotools'),flush=True)
db=COCO(str(gt)); assert min(db.anns)>0 and len(db.anns)==139607
rows=list(csv.DictReader(open(R/'new/strata.csv'))); n=len(rows);assert n==4033
for i,r in enumerate(rows):
    im=db.imgs[i];assert int(r['id'])==i and im['file_name']==r['file'] and im['height']==im['width']==1024
bins={'all':[0,1e10],'S':[0,(32*1.28)**2],'M':[(32*1.28)**2,(96*1.28)**2],'L':[(96*1.28)**2,1e10]}
ng={k:np.zeros((18,n),np.int32) for k in bins}
for a in db.anns.values():
    ar=a['area'];assert ar==a['bbox'][2]*a['bbox'][3] and ar>0 and not a['iscrowd'] and not a.get('ignore')
    for k,(lo,hi) in bins.items():
        if lo<=ar<=hi:ng[k][a['category_id']-1,a['image_id']]+=1
assert np.array_equal(ng['all'],ng['S']+ng['M']+ng['L'])
if tag=='d0s1_800':
    np.savez_compressed('gt.npz',boxes=np.array([(a['category_id'],a['image_id'],*a['bbox']) for a in db.anns.values()]),**ng)
records=pickle.loads(raw.read_bytes());assert len(records)==n and {x['img_id'] for x in records}==set(range(n))
det=[]
for x in records:
    i=int(x['img_id']);p=x['pred_instances'];assert tuple(x['ori_shape'])[:2]==(1024,1024) and tuple(x['img_shape'])==(side,side)
    assert Path(x['img_path']).name==rows[i]['file'] and list(x['text'])==meta['text']
    for (l,t,r,b),c,s in zip(*[np.asarray(p[k]).tolist() for k in ('bboxes','labels','scores')]):
        assert r>l and b>t
        det.append(dict(image_id=i,category_id=meta['ids'][c],bbox=[l,t,r-l,b-t],score=s))
assert len(det)==meta['n']==1209900
print(tag,'prepared',time.ctime(),flush=True)
ev=COCOeval(db,db.loadRes(det),'bbox');ev.params.maxDets=[100];ev.params.areaRng=list(bins.values());ev.params.areaRngLbl=list(bins);ev.evaluate();ev.accumulate()
res={};z=np.load(R/f'stats/{tag}.npz');np.testing.assert_array_equal(z['ngt'],ng['all'])
for j,k in enumerate(bins):
    ap=ev.eval['precision'][:,:,:,j,0].transpose(2,0,1);res[k]=np.array([v[v>=0].mean()*100 if (v>=0).any() else np.nan for v in ap]);
    if k=='all':np.testing.assert_allclose(res[k],meta['100']['by_id'],rtol=0,atol=1e-8)
    for c in range(1,19):
        start=((c-1)*len(bins)+j)*n; e=[a for a in ev.evalImgs[start:start+n] if a];assert e[0]['category_id']==c and e[0]['aRng']==bins[k]
        ids=np.repeat([a['image_id'] for a in e],[len(a['dtScores']) for a in e]);order=np.argsort(-np.concatenate([a['dtScores'] for a in e]),kind='stable')
        ok=np.concatenate([a['dtMatches']>0 for a in e],axis=1);ign=np.concatenate([a['dtIgnore'] for a in e],axis=1)
        bits=lambda x:(x*(1<<np.arange(10))[:,None]).sum(0)
        mat=np.vstack((ids,bits(ok&~ign),bits(ign)))[:,order].astype(np.uint16)
        if k=='all':
            assert not ign.any();np.testing.assert_array_equal(mat[:2],z[f'c{c}_100'])
        else:res[k+str(c)]=mat[:,mat[2]!=1023]
np.savez_compressed(out/(tag+'.npz'),**res);print(tag,'VERIFIED',time.ctime(),flush=True)
