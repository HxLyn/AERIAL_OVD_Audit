from core import *
import pickle,contextlib,io,ctypes as ct,collections,gc
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
assert md.version('pycocotools')=='2.0.8'
fn=ct.CDLL(str(A/'ap.so')).sample;fn.restype=None;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
rec=np.linspace(0,1,101);B=D['bootstrap'];nboot=B['draws']
def draws(split):
    n=586 if split=='dev' else 11738;gen=np.random.Generator(np.random.PCG64(B[split+'_seed']));w=np.ones((nboot+1+(split=='test'),n),np.uint8)
    for i in range(1,nboot+1):
        a=np.bincount(gen.integers(n,size=n),minlength=n);assert a.max()<256;w[i]=a
    if split=='test':
        w[-1]=[x['height']==x['width']==800 for x in read(S/'ditest.json')['images']];assert w[-1].sum()==n-19
    return w
def dets(split,k,u,imgs):
    f=raw(split,k,u)
    if k=='yolo':
        info=read(f.with_suffix('.ok'));assert sha(f)==info['sha'] and [r[:2] for r in info['covered']]==[[x['id'],x['file_name']] for x in imgs]
        rows=read(f);cnt=collections.Counter(r['image_id'] for r in rows);assert all(cnt[i]==n for i,_,n in info['covered']);yield from rows
    else:
        data=pickle.load(open(f,'rb'));assert len(data)==len(imgs)
        for x,img in zip(data,imgs):
            i=int(x['img_id']);assert i==img['id'] and list(x['text'])==words and P(x['img_path']).resolve()==canvas(split,u)/img['file_name'] and tuple(x['ori_shape'])==tuple(x['img_shape'])==(800,800)
            pr=x['pred_instances'];assert len(set(len(pr[y]) for y in ('labels','scores','bboxes','label_names')))==1
            for (l,t,r,b),c,s,name in zip(*[np.asarray(pr[y]).tolist() for y in ('bboxes','labels','scores')],pr['label_names']):
                assert 0<=c<20 and name==words[c];yield dict(image_id=i,category_id=c+1,bbox=[l,t,r-l,b-t],score=s)
def score(split,k,u,W,aux=False):
    tag=k+str(u);dest=P(split)/(tag+('.official' if aux else '')+'.score.json');gtfile=P(f'dev/official{u}.json') if aux else canvas(split,u)/'val.json';f=raw(split,k,u);h=sha(f);gh=sha(gtfile)
    if split=='dev' and k!='yolo':assert h==check('dev/input.json')['files'][str(f)]
    if dest.exists():
        info=read(dest);assert info['pred']==h and info['gt']==gh and info['npz']==sha(dest.with_suffix('.npz'));return
    gt=read(gtfile);imgs=gt['images'];n=len(imgs);assert [x['id'] for x in imgs]==list(range(n)) and gt['categories']==cats and n==W.shape[1];annot=gt['annotations'];shift=int(min(g['id'] for g in annot)==0);ng=np.zeros((20,n),np.int32)
    for g in annot:
        g['id']+=shift;ng[g['category_id']-1,g['image_id']]+=1;assert g['id']>0 and not g.get('ignore') and not g.get('iscrowd')
    assert len(set(g['id'] for g in annot))==len(annot)
    bycat={c:[] for c in ids};counts=np.zeros_like(ng);bad=0
    for d in dets(split,k,u,imgs):
        c=d['category_id'];i=d['image_id'];assert 0<=i<n and 0<=d['score']<=1 and all(map(__import__('math').isfinite,d['bbox']));counts[c-1,i]+=1
        if min(d['bbox'][2:])<=0:bad+=1;continue
        bycat[c].append(d)
    assert counts.sum(0).max()<=300
    print(stamp(),'matching',split,tag,aux,counts.sum(),'invalid',bad,flush=True)
    mat={'ngt':ng};X=np.empty((20,len(W)));ap=[]
    for c in ids:
        with contextlib.redirect_stdout(io.StringIO()):
            co=COCO();co.dataset=dict(images=imgs,categories=[v for v in cats if v['id']==c],annotations=[g for g in annot if g['category_id']==c]);co.createIndex();det=bycat.pop(c)
            if det:dt=co.loadRes(det)
            else:dt=COCO();dt.dataset=dict(images=imgs,categories=co.dataset['categories'],annotations=[]);dt.createIndex()
            ev=COCOeval(co,dt,'bbox');p=ev.params;p.maxDets=[100];p.areaRng=p.areaRng[:1];p.areaRngLbl=['all'];ev.evaluate();ev.accumulate();v=ev.eval['precision'];assert (v>=0).all();ap.append(float(v.mean()*100))
            e=[x for x in ev.evalImgs if x];assert not any(x['gtIgnore'].any() or x['dtIgnore'].any() for x in e)
            z=np.argsort(-np.concatenate([x['dtScores'] for x in e]),kind='stable');idx=np.repeat([x['image_id'] for x in e],[len(x['dtScores']) for x in e]);ok=np.concatenate([x['dtMatches']>0 for x in e],axis=1)
            row=np.ascontiguousarray(np.vstack([idx,(ok*(1<<np.arange(10))[:,None]).sum(0)])[:,z],dtype='uint16');mat[str(c)]=row
            fn(row.shape[1],*W.shape,*[a.ctypes.data for a in [row,ng[c-1],W,rec,X[c-1]]]);del ev,det,dt,co,e,ok
    np.testing.assert_allclose(X[:,0],ap,rtol=0,atol=1e-8);diff=None
    if split=='dev' and k!='yolo' and not aux:
        ref={int(r['id']):float(r['AP100']) for r in csv.DictReader(open('dior_ap.csv')) if r['tag']==tag+'_800'};diff=float(np.max(np.abs(np.array(ap)-[ref[c] for c in ids])));assert diff<1e-8,diff
    np.savez_compressed(dest.with_suffix('.npz'),**mat,ap=X.T);save(dest,dict(tag=tag,split=split,at=stamp(),gt=gh,pred=h,images=n,nGT=len(annot),shift=shift,boxes=int(counts.sum()),invalid=bad,at300=int((counts.sum(0)==300).sum()),over100=int((counts>100).sum()),max_export=int(counts.sum(0).max()),ap=ap,mean=float(np.mean(ap)),legacy_max_err=diff,weighted_err=float(np.max(abs(X[:,0]-ap))),npz=sha(dest.with_suffix('.npz'))));print(stamp(),'done',tag,np.mean(ap),diff,flush=True);gc.collect()
if __name__=='__main__':
    split=sys.argv[1];assert split in ('dev','test');check('dev/input.json');aux='official' in sys.argv
    if split=='test':
        for p in ('dev/lock.json','test/input.json','test/exports.json'):
            for f,h in check(p)['files'].items():assert sha(f)==h,f
    W=draws(split);path=P(split)/'draws.npy'
    if path.exists():assert np.array_equal(np.load(path),W)
    else:np.save(path,W)
    for k in keys:
        for u in scales:score(split,k,u,W[:1] if aux else W,aux)
