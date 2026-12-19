"""R13 diagnostic geometry controls. Existing DIOR splits are already observed."""
from pathlib import Path as P
import os, sys, json, hashlib, time, subprocess, copy, itertools
from datetime import datetime
import numpy as np
import cv2

A = P(__file__).resolve().parent
C = A.parent
D = C / '_p1_20261217'
R = C / '_r5_20261213'
I = C / '_p1b_20261217'
PY_DINO = '/opt/conda/envs/lae/bin/python'
PY_OTHER = '/opt/conda/envs/lae_torch2/bin/python'
MODELS = ['lft', 'zs', 'yolo']
MODES = ['q0', 'q1', 'q2', 'q3']
WEIGHTS = [C/'weights/lae_dino_swint_fintune_dior-e612b298.pth',
           C/'weights/lae_dino_swint_lae1m-28ca3a15.pth',
           C/'yolov8s-worldv2.pt', I/'weights/itc_ovad_lae1m.pth']
cv2.setNumThreads(1)
os.environ.update(YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled')

def now():
    return datetime.now().astimezone().isoformat()

def read(p):
    return json.loads(P(p).read_bytes())

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4194304), b''):
            h.update(b)
    return h.hexdigest()

def save(p, value):
    p = P(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open('x') as f:
        json.dump(value, f, allow_nan=False, separators=(',', ':'))

def source(split):
    return R/'canvas/400_800' if split == 'dev' else D/'canvas/400'

def folder(split, mode):
    return source(split)

def dest(split, k, mode, smoke=False):
    return A/('smoke' if smoke else split)/(k+'_'+mode)

def verify_plan():
    assert sha(A/'PLAN.json') == (A/'PLAN.sha256').read_text().strip()
    plan = read(A/'PLAN.json')
    for f, h in plan['code'].items():
        assert sha(A/f) == h, f
    return plan


def infer(split,k,mode,smoke=False):
    import pickle
    plan=verify_plan();audit=read(A/'inputs.json')
    assert split in ['dev','test'] and k in MODELS and mode in MODES
    if split=='test':
        assert sha(A/'dev_lock.json')==(A/'dev_lock.sha256').read_text().strip()
        for f,h in read(A/'dev_lock.json')['files'].items():assert sha(f)==h,f
    dr=source(split);gt=read(dr/'val.json')
    assert sha(dr/'val.json')==audit['splits'][split]['gt_source']
    ids=plan['groups'][mode]
    words=[gt['categories'][i-1]['name'] for i in ids]
    assert [c['id'] for c in gt['categories']]==list(range(1,21))
    ims=gt['images'][:2] if smoke else gt['images'];rows=audit['splits'][split]['images']
    assert all(sha(dr/im['file_name'])==row['source'] for im,row in zip(ims,rows))
    wt=WEIGHTS[MODELS.index(k)];assert sha(wt)==audit['weights'][MODELS.index(k)]
    out=dest(split,k,mode,smoke);out.parent.mkdir(exist_ok=True,parents=True)
    if out.with_suffix('.ok').exists():
        info=read(out.with_suffix('.ok'));assert sha(info['prediction'])==info['sha'];return
    start=time.monotonic()
    print(now(),'INFER',split,k,mode,words,'SMOKE',smoke,flush=True)
    if k in ['lft','zs']:
        from mmengine.config import Config
        cfg=Config.fromfile(str(D/f'cfg/{k}400.py'))
        data=cfg.test_dataloader.dataset;data.data_root=str(dr)+'/'
        text=[v for v in data.pipeline if v.type=='R5Text'];assert len(text)==1
        text[0].words=words
        assert any(v.type=='FixScaleResize' for v in data.pipeline)
        if smoke:
            small=copy.deepcopy(gt);small['images']=ims;present={x['id'] for x in ims}
            small['annotations']=[x for x in gt['annotations'] if x['image_id'] in present]
            f=out.with_suffix('.gt.json');save(f,small);data.ann_file=str(f)
        target=out.with_suffix('.pkl');assert not target.exists()
        cfg.test_evaluator.out_file_path=str(target);cfg.work_dir=str(out)+'.work'
        cf=out.with_suffix('.py');cfg.dump(str(cf))
        env=dict(os.environ,PYTHONPATH='.'+os.pathsep+str(R))
        subprocess.run([PY_DINO,'tools/test.py',str(cf),str(wt),'--work-dir',cfg.work_dir],cwd=C/'mmdetection_lae',env=env,check=True)
        pred=pickle.load(target.open('rb'));assert len(pred)==len(ims)
        for im,p in zip(ims,pred):
            assert p['img_id']==im['id'] and tuple(p['ori_shape'])==tuple(p['img_shape'])==(800,800)
            assert list(p['text'])==words and len(p['pred_instances']['scores'])<=300
            labels=np.asarray(p['pred_instances']['labels']);assert np.all((labels>=0)&(labels<5))
        cover=[[im['id'],im['file_name'],len(p['pred_instances']['scores'])] for im,p in zip(ims,pred)]
    else:
        import torch
        from ultralytics import YOLO
        torch.manual_seed(20261218)
        net=YOLO(str(wt));net.set_classes(words)
        opts=read(D/'dev/input.json')['yolo'];assert opts['imgsz']==800
        target=out.with_suffix('.json');assert not target.exists()
        part=out.with_suffix('.json.part');cover=[];total=0
        with part.open('x') as f:
            f.write('[')
            for off in range(0,len(ims),8):
                batch=ims[off:off+8];xs=[cv2.imread(str(dr/x['file_name'])) for x in batch]
                assert all(x.shape==(800,800,3) for x in xs)
                pred=net.predict(xs,**opts);block=[]
                for im,p in zip(batch,pred):
                    bb=p.boxes.data.cpu().tolist();assert len(bb)<=300
                    cover.append([im['id'],im['file_name'],len(bb)])
                    for l,t,r,b,s,c in bb:
                        assert c==int(c) and 0<=c<5
                        block.append(dict(image_id=im['id'],category_id=ids[int(c)],score=s,bbox=[l,t,r-l,b-t]))
                if total and block:f.write(',')
                f.write(json.dumps(block,allow_nan=False,separators=(',',':'))[1:-1]);total+=len(block)
                if off%400==0:print(now(),split,k,mode,off,total,flush=True)
            f.write(']')
        part.rename(target)
    save(out.with_suffix('.ok'),dict(at=now(),prediction=str(target),sha=sha(target),covered=cover,weights=sha(wt),
        gt=sha(dr/'val.json'),seconds=time.monotonic()-start,plan=sha(A/'PLAN.json'),script=sha(__file__),
        queried_ids=ids,words=words,smoke=smoke))
    print(now(),'INFERENCE_DONE',split,k,mode,flush=True)
def score(split,k,mode):
    import pickle,collections,contextlib,io,ctypes as ct
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    out=dest(split,k,mode);info=read(out.with_suffix('.ok'));p=P(info['prediction']);assert sha(p)==info['sha']
    dr=folder(split,mode);gt=read(dr/'val.json');assert info['gt']==sha(dr/'val.json')
    n=len(gt['images']);ids=read(A/'PLAN.json')['groups'][mode];words=[gt['categories'][i-1]['name'] for i in ids]
    if out.with_suffix('.ap.npz').exists():return
    bycat={c:[] for c in range(1,21)};ng=np.zeros((20,n),np.int32)
    shift=int(min(g['id'] for g in gt['annotations'])==0)
    for g in gt['annotations']:
        g['id']+=shift;ng[g['category_id']-1,g['image_id']]+=1
        assert not g.get('ignore') and not g.get('iscrowd')
    cover=collections.Counter()
    if p.suffix=='.pkl':
        pred=pickle.load(p.open('rb'));assert len(pred)==n
        for im,z in zip(gt['images'],pred):
            assert z['img_id']==im['id'] and list(z['text'])==words
            pr=z['pred_instances']
            for (l,t,r,b),c,s in zip(*[np.asarray(pr[v]).tolist() for v in ['bboxes','labels','scores']]):
                c=ids[int(c)];bycat[c].append(dict(image_id=im['id'],category_id=c,score=s,bbox=[l,t,r-l,b-t]));cover[im['id']]+=1
    else:
        for d in read(p):bycat[d['category_id']].append(d);cover[d['image_id']]+=1
    assert [[im['id'],im['file_name'],cover[im['id']]] for im in gt['images']]==info['covered']
    W=np.ones((1,n),np.uint8) if split=='dev' else np.ascontiguousarray(np.load(D/'test/draws.npy')[:2001])
    assert W.shape[1]==n and np.all(W[0]==1)
    fn=ct.CDLL(str(D/'ap.so')).sample;fn.restype=None;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    rec=np.linspace(0,1,101);X=np.empty((20,len(W)));mat={'ngt':ng};official=[]
    for c in range(1,21):
        det=[d for d in bycat.pop(c) if min(d['bbox'][2:])>0]
        with contextlib.redirect_stdout(io.StringIO()):
            co=COCO();co.dataset=dict(images=gt['images'],categories=gt['categories'],annotations=[g for g in gt['annotations'] if g['category_id']==c]);co.createIndex()
            if det:dt=co.loadRes(det)
            else:dt=COCO();dt.dataset=dict(images=gt['images'],categories=gt['categories'],annotations=[]);dt.createIndex()
            ev=COCOeval(co,dt,'bbox');pa=ev.params;pa.catIds=[c];pa.maxDets=[100];pa.areaRng=pa.areaRng[:1];pa.areaRngLbl=['all'];ev.evaluate();ev.accumulate()
            precision=ev.eval['precision'];assert np.all(precision>=0);official.append(precision.mean()*100)
            e=[x for x in ev.evalImgs if x];assert not any(v['gtIgnore'].any() or v['dtIgnore'].any() for v in e)
            order=np.argsort(-np.concatenate([v['dtScores'] for v in e]),kind='stable')
            ix=np.repeat([v['image_id'] for v in e],[len(v['dtScores']) for v in e])
            matches=np.concatenate([v['dtMatches']>0 for v in e],axis=1)
            row=np.ascontiguousarray(np.vstack([ix,(matches*(1<<np.arange(10))[:,None]).sum(0)])[:,order],dtype=np.uint16)
            mat[str(c)]=row
            fn(row.shape[1],*W.shape,*[v.ctypes.data for v in [row,ng[c-1],W,rec,X[c-1]]])
        print(now(),'AP',split,k,mode,c,X[c-1,0],flush=True)
    np.testing.assert_allclose(X[:,0],official,rtol=0,atol=1e-8)
    np.savez_compressed(out.with_suffix('.ap.npz'),ap=X.T,**mat)
    save(out.with_suffix('.score.json'),dict(at=now(),ap=official,mean=float(np.mean(official)),prediction=info['sha'],gt=info['gt'],weights=hashlib.sha256(W).hexdigest(),n=n,draws=len(W)-1,npz=sha(out.with_suffix('.ap.npz'))))


def lock():
    plan=verify_plan()
    base=np.stack([np.load(D/f'dev/{k}800.score.npz')['ap'][0] for k in MODELS],-1)
    default=int(np.argmax(base.mean(0)));files={};decisions={}
    for mode in MODES:
        ids=np.array(plan['groups'][mode])-1
        short=np.stack([np.load(dest('dev',k,mode).with_suffix('.ap.npz'))['ap'][0] for k in MODELS],-1)
        full=np.stack([np.load(D/f'dev/{k}400.score.npz')['ap'][0] for k in MODELS],-1)
        a=short[ids].mean(0);b=full[ids].mean(0)
        chosen=int(np.argmax(a));old=int(np.argmax(b))
        ordered=np.sort(a)
        decisions[mode]=dict(ids=(ids+1).tolist(),chosen=chosen,full_chosen=old,short_dev=a.tolist(),full_dev=b.tolist(),
            short_selection_margin=float(ordered[-1]-ordered[-2]),short_vs_default=float(a[chosen]-a[default]))
        for k in MODELS:
            for suffix in ['.ap.npz','.score.json','.ok']:
                p=dest('dev',k,mode).with_suffix(suffix);files[str(p)]=sha(p)
    for k in MODELS:
        for u in [400,800]:
            p=D/f'dev/{k}{u}.score.npz';files[str(p)]=sha(p)
    for name in ['PLAN.json','prompt.py','controller.py','inputs.json']:
        p=A/name;files[str(p)]=sha(p)
    save(A/'dev_lock.json',dict(at=now(),default=default,decisions=decisions,files=files,diagnostic=True))
    (A/'dev_lock.sha256').write_text(sha(A/'dev_lock.json'))
    print(now(),'DEV_LOCKED',sha(A/'dev_lock.json'),flush=True)

def summarize():
    plan=verify_plan();locked=read(A/'dev_lock.json');g=locked['default']
    full=np.stack([np.load(D/f'test/{k}400.score.npz')['ap'][:2001] for k in MODELS],-1)
    assert full.shape==(2001,20,3)
    curves={};rows={}
    for mode,d in locked['decisions'].items():
        ids=np.array(d['ids'])-1;a=d['chosen'];b=d['full_chosen']
        short=np.stack([np.load(dest('test',k,mode).with_suffix('.ap.npz'))['ap'] for k in MODELS],-1)
        assert short.shape==full.shape
        s=short[:,ids].mean(1);f=full[:,ids].mean(1)
        values=dict(short_selection_gain=s[:,a]-s[:,g],full_selection_gain=f[:,b]-f[:,g],
            short_choice_on_full=f[:,a]-f[:,g],full_choice_on_short=s[:,b]-s[:,g],
            selected_prompt_difference=s[:,a]-f[:,b],
            change_in_selection_gain=(s[:,a]-s[:,g])-(f[:,b]-f[:,g]))
        curves[mode]=values
        rows[mode]=dict(short_choice=MODELS[a],full_choice=MODELS[b],short_ap=s[0].tolist(),full_ap=f[0].tolist(),
            dev=d,estimates={k:dict(point=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist()) for k,v in values.items()})
    mean={}
    for key in next(iter(curves.values())):
        v=np.mean([x[key] for x in curves.values()],axis=0)
        mean[key]=dict(point=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist())
    save(A/'short_query_results.json',dict(at=now(),diagnostic=True,default=MODELS[g],groups=rows,mean=mean,
        limitation='Four seeded disjoint inventories covering20 classes. Image resampling intervals conditional on these four inventories. No population claim over all15504 inventories.'))
    print(json.dumps(mean,indent=2),flush=True)

if __name__=='__main__':
    os.chdir(A);action=sys.argv[1]
    if action=='infer':infer(*sys.argv[2:5],smoke='smoke' in sys.argv)
    elif action=='score':score(*sys.argv[2:5])
    elif action=='lock':lock()
    elif action=='summarize':summarize()
