from common import *
import ctypes as ct,numpy as np,contextlib,io
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import yaml
m=check();out=A/'stats';out.mkdir()
fn=ct.CDLL(str(R/'ap.so')).sample;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
images=read(R/'val.json')['images'];N=len(images);assert [i['id'] for i in images]==list(range(4033))
parents,j=np.unique([i['file_name'].split('_')[0] for i in images],return_inverse=True);assert len(parents)==593
rng=np.random.default_rng(20261213);weights=rng.multinomial(593,np.full(593,1/593),size=2000);assert weights.max()<256
W=np.ones((2001,N),np.uint8);W[1:]=weights[:,j];rec=np.linspace(0,1,101)
C16=read(R/'new/design.json')['supported'];assert C16==list(range(1,16))+[17]
configs=[]
for s in gpus:
    dr=A/str(s);z=read(dr/'trained.json');args=dr/'fit2/args.yaml';assert z['sha']==sha(z['weights']) and z['args']==sha(args)
    cfg=yaml.safe_load(args.read_text());assert cfg['imgsz']==s and cfg['batch']==8 and cfg['seed']==20261030 and cfg['epochs']==32
    configs.append({k:v for k,v in cfg.items() if k not in ('imgsz','data','project','save_dir')})
assert configs[0]==configs[1]
def evaluate(s,u):
    tag=f'y{s}_{u}';print(now(),tag,flush=True);dr=A/str(s);f=dr/f'pred_{u}.json';v=read(f.with_suffix('.ok'))
    assert sha(f)==v['sha'] and v['weights']==read(dr/'trained.json')['sha'] and (v['side'],v['test'])==(s,u)
    gt=COCO(str(R/'val.json'));det=read(f);ctrs=collections.Counter(d['image_id'] for d in det)
    assert len(det)==v['boxes'] and v['coverage']==[[i['id'],i['file_name'],ctrs[i['id']]] for i in images] and max(ctrs.values())<=300
    assert all(d['image_id'] in gt.imgs and d['category_id'] in gt.cats for d in det)
    ev=COCOeval(gt,gt.loadRes(det),'bbox');ev.params.maxDets=[100];ev.params.areaRng=ev.params.areaRng[:1];ev.params.areaRngLbl=['all'];ev.evaluate();ev.accumulate()
    p=ev.eval['precision'][:,:,:,0,0];assert np.all(p>=0);truth=p.mean((0,1))*100
    mat=np.empty((2001,18),np.float64,order='F')
    for k in range(18):
        e=[q for q in ev.evalImgs if q and q['category_id']==k+1];assert all(not q['gtIgnore'].any() and not q['dtIgnore'].any() for q in e)
        cnt=np.zeros(N,np.int32)
        for q in e:cnt[q['image_id']]=len(q['gtIds'])
        assert (len(set(j[cnt>0]))>=10)==(k+1 in C16)
        idx=np.argsort(-np.concatenate([q['dtScores'] for q in e]),kind='stable');ids=np.repeat([q['image_id'] for q in e],[len(q['dtScores']) for q in e]);ok=np.concatenate([q['dtMatches']>0 for q in e],axis=1)
        b=np.ascontiguousarray(np.vstack([ids,(ok*(1<<np.arange(10))[:,None]).sum(0)])[:,idx],dtype=np.uint16)
        dest=mat[:,k];assert dest.flags.c_contiguous
        fn(len(idx),*W.shape,*[x.ctypes.data for x in (b,cnt,W,rec,dest)])
    np.testing.assert_allclose(mat[0],truth,atol=1e-8,rtol=0);np.savez_compressed(out/(tag+'.npz'),full100=mat)
    save(out/(tag+'.json'),dict(by_id=truth.tolist(),sha=v['sha'],boxes=len(det),invalid=v['invalid'],at300=sum(z==300 for z in ctrs.values()),max_abs_error=float(abs(truth-mat[0]).max())))
    return mat
x={(s,u):evaluate(s,u) for s in gpus for u in scales}
report={}
for name,cats in [('C16',C16),('C18',list(range(1,19)))]:
    y={(s,u):a[:,np.array(cats)-1].mean(1) for (s,u),a in x.items()};G={u:y[960,u]-y[640,u] for u in scales}
    z={f'Y{s}_{u}':a for (s,u),a in y.items()};z.update({f'G{u}':a for u,a in G.items()});z['J']=G[1280]-G[800]
    report[name]={}
    for key,a in z.items():
        b=a[1:][np.isfinite(a[1:])];report[name][key]=dict(value=float(a[0]),valid=len(b),ci=np.quantile(b,[.025,.975]).tolist() if len(b)>=1900 else None)
    valid=np.isfinite(z['J'][1:]);report[name]['negative_to_positive']=int(((G[800][1:]<0)&(G[1280][1:]>0)&valid).sum())
save(out/'summary.json',report);print(now(),report,flush=True)
files=[p for d in [out,A/'640',A/'960'] for p in d.iterdir() if p.is_file() and p.suffix in ('.json','.npz','.ok','.yaml')]+[A/'inputs.json',A/'scripts2.sha256']
save(A/'finished.json',dict(at=now(),hashes={str(p):sha(p) for p in files}))
