"""Run with python -B -u from the trusted project export root. JSONL stdout."""
import numpy as np,pickle,json,hashlib,collections,contextlib,io,base64,importlib.metadata,gc
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
GT=Path('../LAE-DINO/data/LAE-FOD/DOTAv2/DOTAv2_val.json');train=GT.with_name('DOTAv2_train.json')
sha={'dumps/sweep5/lae_d1_t1152.pkl': '2029a54b9d8c5299a384fb8718d6222fcd775ffb1022ec534702120bfff8a38f', 'dumps/decomp32/d0_t800.pkl': '8c121327157d2be714567fa912aca8de2f98d3d7c089a220823428f10c56a6c4', 'dumps/decomp32/d1_t800.pkl': 'ccefd2798d57642636053fe26c0bd26ecc91288a7df46065b6a0bb098ad495fa', 'dumps/decomp32/d1_t1024.pkl': '1a46af1b089874aafade21772621c22f792411bb02b36ae20193a4baa8e42f2c', 'dumps/sweep5/lae_d0_t1280.pkl': 'e33562d2965e505d2eccbb0d70fe82c3ffee3cf1d994471b2c58212c5b09a22f', 'dumps/sweep5/lae_d1_t1280.pkl': 'fb8ab6acfc64c1efd10ec23152a7d53d74a277e52582c42ec4209c33a514e02b'}
sha[str(GT)]='284598d7db27e34341bf9ca5969035849854065f885d5841cd4107387b551330'
sha[str(train)]='0f7051b00e904813c09521db6628ef1e16035d32e519a3998b9bb52341d51a3f'
for f,h in sha.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
print(json.dumps(dict(inputs=sha,numpy=np.__version__,pycocotools=importlib.metadata.version('pycocotools'))))
files=[GT,Path('dumps/decomp32/d1_t1024.pkl'),Path('dumps/sweep5/lae_d1_t1152.pkl')]
a=json.loads(GT.read_bytes()); groups=collections.defaultdict(list)
for g in a['annotations']:
    assert not g.get('iscrowd',0) and not g.get('ignore',0)
    groups[g['image_id'],g['category_id']].append(g)
N=len(a["annotations"]);assert sorted(g["id"] for g in a["annotations"])==list(range(N))
probes=[.10,.20,.30];hits=np.zeros((2,3,N),dtype=bool);typ=np.zeros((3,N),int);sublow=np.zeros((3,N),bool)
for f,p in enumerate(files[1:3]):
    preds={z['img_id']:z['pred_instances'] for z in pickle.loads(p.read_bytes())}
    for (i,c),gs in groups.items():
        ids=np.array([g['id'] for g in gs]);gt=np.array([g['bbox'] for g in gs],float);gt[:,2:]+=gt[:,:2]
        pr=preds[i]; sub=np.flatnonzero(np.asarray(pr['labels'])==c-1);sc=np.asarray(pr['scores'],float);sub=sub[np.argsort(-sc[sub],kind='stable')]; b=np.asarray(pr['bboxes'],float)[sub];sc=sc[sub]
        inter=np.maximum(0,np.minimum(b[:,None,2:],gt[None,:,2:])-np.maximum(b[:,None,:2],gt[None,:,:2])).prod(2)
        iou=inter/((b[:,2:]-b[:,:2]).prod(1)[:,None]+(gt[:,2:]-gt[:,:2]).prod(1)[None,:]-inter)
        for j,t in enumerate(probes):
            k=int(sum(sc>=t));m=min(k,100);used=np.zeros(len(gs),bool)
            for row in iou[:m]:
                elig=np.flatnonzero((row>=.5)&(~used))
                if elig.size:
                    best=elig[::-1][np.argmax(row[elig[::-1]])];used[best]=True
            hits[f,j,ids]=used
            if f==1:
                typ[j,ids]=np.select([(iou[:m]>=.5).any(0),(iou[:k]>=.5).any(0),(iou>=.5).any(0),(iou[:k]>0).any(0)],[2,1,3,4],default=5)
                sublow[j,ids]=(iou[:100]>=.5).any(0)
miss=~hits[:,2].any(0)
for j,t in enumerate(probes):
    aa,bb=hits[:,j];mm=~(aa|bb);codes=typ[j];print(json.dumps(dict(gate=t,hit_hit=int(sum(aa&bb)),only_a=int(sum(aa&~bb)),only_b=int(sum(~aa&bb)),both_miss=int(sum(mm)),candidate_groups=np.bincount(codes,minlength=6)[1:].tolist(),low_inside100=int(sum(sublow[j]&(codes==3))),groups_dynamic=np.bincount(codes[mm],minlength=6)[1:].tolist(),groups_fixed_030=np.bincount(codes[miss],minlength=6)[1:].tolist())))
gt=COCO();gt.dataset=a
for g in a['annotations']:g['id']+=1
with contextlib.redirect_stdout(io.StringIO()):gt.createIndex()
def prefix(x):return Path(x['file_name']).name.split('_')[0]
train_names={prefix(x) for x in json.loads(train.read_bytes())['images']}
prfx={i:prefix(x) for i,x in gt.imgs.items()}; subs={'all':sorted(gt.imgs),'shared':sorted(i for i,p in prfx.items() if p in train_names),'other':sorted(i for i,p in prfx.items() if p not in train_names)}
assert list(map(len,subs.values()))==[874,829,45]
clusters=sorted(set(prfx.values()));idx={i:clusters.index(p) for i,p in prfx.items()}
ngt=np.zeros((18,len(clusters)),np.int32)
for g in gt.anns.values():ngt[g['category_id']-1,idx[g['image_id']]]+=1
keep=np.array([p in train_names for p in clusters]); raw={'ngt':ngt,'shared':keep}
for name,ids in subs.items():
 counts=np.array([[len(groups[i,c]) for i in ids] for c in range(1,19)])
 print(json.dumps(dict(sub=name,n=len(ids),prefixes=len(set(prfx[i] for i in ids)),gt=counts.sum(1).tolist(),tiles=(counts>0).sum(1).tolist())))
def load(f):
 z=pickle.loads(Path(f).read_bytes());out=[];assert len(z)==874 and set(x['img_id'] for x in z)==set(gt.imgs)
 for x in z:
  p=x['pred_instances']
  for b,s,c in zip(*[np.asarray(p[k]).tolist() for k in ('bboxes','scores','labels')]):
   l,t,r,d=b;assert r>l and d>t
   out.append(dict(image_id=int(x['img_id']),category_id=c+1,bbox=[l,t,r-l,d-t],score=s))
 return out
def run(det,key,split=False):
 with contextlib.redirect_stdout(io.StringIO()):
  ev=COCOeval(gt,gt.loadRes(det),'bbox');ev.params.maxDets=[100];ev.params.areaRng=ev.params.areaRng[:1];ev.params.areaRngLbl=['all'];ev.evaluate()
 original=ev.evalImgs
 for name,ids in subs.items():
  if name!='all' and not split:continue
  # Preserve complete image indexing: subset parameters alone can reindex offsets.
  pool=set(ids);ev.evalImgs=[x if x and x["image_id"] in pool else None for x in original]
  with contextlib.redirect_stdout(io.StringIO()):ev.accumulate()
  p=ev.eval['precision'][:,:,:,0,0];v=[100*float(x[x>=0].mean()) if (x>=0).any() else None for x in p.transpose((2,0,1))]
  print(json.dumps(dict(key=key,split=name,ap=float(np.mean([x for x in v if x is not None])),by_id=v)))
  if not split or name!='all':continue
  for c in range(1,19):
   e=[x for x in ev.evalImgs if x and x['category_id']==c];assert all(not x['dtIgnore'].any() and not x['gtIgnore'].any() for x in e)
   order=np.argsort(-np.concatenate([x['dtScores'] for x in e]),kind='stable')
   cid=np.repeat([idx[x['image_id']] for x in e],[len(x['dtScores']) for x in e]);ok=np.concatenate([x['dtMatches']>0 for x in e],axis=1)
   raw[key+'_'+str(c)]=np.vstack([cid,(ok*(1<<np.arange(10))[:,None]).sum(0)])[:,order].astype('uint16')
base=load(files[2]);run(base,'base')
for q,t in enumerate(probes):
 miss=~hits[:,q].any(0)
 for k,sel in [('only1024',hits[0,q]&~hits[1,q]),('joint',miss)]+[('G'+str(j),miss&(typ[q]==j)) for j in range(1,6)]:
  add=[dict(image_id=g['image_id'],category_id=g['category_id'],bbox=list(g['bbox']),score=1.) for g in gt.dataset['annotations'] if sel[g['id']-1]]
  counter=lambda det:collections.Counter((d['image_id'],d['category_id']) for d in det)
  n0=counter(base); n1=counter(add); displaced=sum(min(n0[b],100)-min(n0[b],max(0,100-v)) for b,v in n1.items())
  print(json.dumps(dict(gate=t,added=k,n=len(add),displaced=displaced,dropped_added=sum(max(0,v-100) for v in n1.values()))));run(base+add,str(t)+'_'+k);gc.collect()
