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
MODELS = ['lft', 'zs', 'yolo', 'itc']
MODES = ['native400', 'lowres800']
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
    return A/'images'/split/mode

def dest(split, k, mode, smoke=False):
    return A/('smoke' if smoke else split)/(k+'_'+mode)

def verify_plan():
    assert sha(A/'PLAN.json') == (A/'PLAN.sha256').read_text().strip()
    plan = read(A/'PLAN.json')
    for f, h in plan['code'].items():
        assert sha(A/f) == h, f
    return plan

def prepare():
    from concurrent.futures import ThreadPoolExecutor
    verify_plan()
    audit = dict(at=now(), splits={}, weights=[sha(p) for p in WEIGHTS])
    old = read(D/'design.json')['weights_sha256']
    assert audit['weights'][:3] == list(old.values())
    assert audit['weights'][3] == '8f86c9f38bf9aa8b09d0cf87900194b02ba1e9f1854f471c433a7c374cb64c59'
    for split, n in [('dev', 586), ('test', 11738)]:
        src = source(split)
        gt = read(src/'val.json')
        assert len(gt['images']) == n
        for mode in MODES:
            folder(split, mode).mkdir(parents=True, exist_ok=True)
        def one(im):
            p = src/im['file_name']
            x = cv2.imread(str(p)); assert x.shape == (800,800,3)
            low = x[200:600,200:600].copy(); assert low.shape == (400,400,3)
            assert np.array_equal(x[:200], np.full_like(x[:200],128))
            row = dict(id=im['id'],file=im['file_name'],source=sha(p),outputs={})
            for mode in MODES:
                y = low if mode == 'native400' else cv2.resize(low,(800,800),interpolation=cv2.INTER_LANCZOS4)
                out = folder(split, mode)/im['file_name']
                assert not out.exists()
                assert cv2.imwrite(str(out),y,[cv2.IMWRITE_PNG_COMPRESSION,1])
                assert np.array_equal(cv2.imread(str(out)),y)
                row['outputs'][mode] = sha(out)
            return row
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(one,gt['images']))
        manifests = {}
        for mode in MODES:
            factor = 1 if mode == 'native400' else 2
            out = copy.deepcopy(gt)
            for im in out['images']:
                im.update(width=400*factor,height=400*factor)
            for orig, ann in zip(gt['annotations'],out['annotations']):
                x,y,w,h=orig['bbox']
                ann.update(bbox=[(x-200)*factor,(y-200)*factor,w*factor,h*factor],area=w*h*factor**2)
                assert min(w,h)>0
                np.testing.assert_allclose(np.array(ann['bbox'])/factor+[200,200,0,0],orig['bbox'],rtol=0,atol=1e-10)
                ann.pop('segmentation',None)
            f=folder(split,mode)/'val.json';save(f,out);manifests[mode]=sha(f)
        audit['splits'][split] = dict(count=n, gt_source=sha(src/'val.json'),gt=manifests,images=rows)
        print(now(),'prepared',split,n,flush=True)
    audit['helper_files'] = {str(p):sha(p) for p in [R/'r5text.py',I/'itc.py',D/'ap.so',D/'test/draws.npy']}
    save(A/'inputs.json',audit)
    print(now(),'PREPARED',sha(A/'inputs.json'),flush=True)

def infer(split,k,mode,smoke=False):
    plan=verify_plan(); audit=read(A/'inputs.json')
    assert split in ['dev','test'] and k in MODELS and mode in MODES
    if split=='test' and not smoke:
        assert sha(A/'dev_lock.json')==(A/'dev_lock.sha256').read_text().strip()
        lock=read(A/'dev_lock.json')
        for f,h in lock['files'].items():assert sha(A/f)==h,f
    dr=folder(split,mode); gt=read(dr/'val.json')
    assert sha(dr/'val.json')==audit['splits'][split]['gt'][mode]
    rows=audit['splits'][split]['images'];ims=gt['images'][:2] if smoke else gt['images']
    assert all(sha(dr/im['file_name'])==row['outputs'][mode] for im,row in zip(ims,rows))
    wt=WEIGHTS[MODELS.index(k)];assert sha(wt)==audit['weights'][MODELS.index(k)]
    words=[c['name'] for c in gt['categories']];assert [c['id'] for c in gt['categories']]==list(range(1,21))
    out=dest(split,k,mode,smoke);out.parent.mkdir(parents=True,exist_ok=True)
    if out.with_suffix('.ok').exists():
        info=read(out.with_suffix('.ok'));assert sha(P(info['prediction']))==info['sha'];return
    start=time.monotonic();side=400 if mode=='native400' else 800
    print(now(),'INFER',split,k,mode,smoke,os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
    if k in ['lft','zs']:
        from mmengine.config import Config
        cfg=Config.fromfile(str(D/f'cfg/{k}400.py'))
        data=cfg.test_dataloader.dataset
        data.data_root=str(dr)+'/'
        data.pipeline=[v for v in data.pipeline if v.type!='FixScaleResize']
        assert [v.type for v in data.pipeline]==['LoadImageFromFile','LoadAnnotations','R5Text','PackDetInputs']
        data.pipeline.insert(-1,dict(type='R13IdentityGeometry'))
        cfg.custom_imports.imports.append('r13geometrymeta')
        if smoke:
            small=copy.deepcopy(gt);small['images']=ims;ids={x['id'] for x in ims}
            small['annotations']=[x for x in gt['annotations'] if x['image_id'] in ids]
            f=out.with_suffix('.gt.json');save(f,small);data.ann_file=str(f)
        target=out.with_suffix('.pkl');assert not target.exists()
        cfg.test_evaluator.out_file_path=str(target);cfg.work_dir=str(out)+'.work'
        cf=out.with_suffix('.py');cfg.dump(str(cf))
        cmd=[PY_DINO,'tools/test.py',str(cf),str(wt),'--work-dir',cfg.work_dir]
        env=dict(os.environ,PYTHONPATH='.'+os.pathsep+str(R)+os.pathsep+str(A))
        subprocess.run(cmd,cwd=C/'mmdetection_lae',env=env,check=True)
        import pickle
        pred=pickle.load(target.open('rb'));assert len(pred)==len(ims)
        for im,p in zip(ims,pred):
            assert p['img_id']==im['id'] and tuple(p['ori_shape'])==tuple(p['img_shape'])==(side,side)
            assert list(p['text'])==words and len(p['pred_instances']['scores'])<=300
        cover=[[im['id'],im['file_name'],len(p['pred_instances']['scores'])] for im,p in zip(ims,pred)]
    else:
        import torch
        torch.manual_seed(20261218)
        if k=='itc':
            sys.path.insert(0,str(I));old=P.cwd();os.chdir(I)
            import itc
            net,post=itc.model();os.chdir(old)
            # Rebuild only non-learned CPU geometry caches for the actual tensor size.
            enc,dec=net.encoder,net.decoder
            assert enc.eval_spatial_size is not None and dec.eval_spatial_size is not None
            signature=[(n,p.data_ptr(),p._version,tuple(p.shape)) for n,p in net.named_parameters()]
            old_pos={idx:getattr(enc,f'pos_embed{idx}').clone() for idx in enc.use_encoder_idx}
            old_anchors,old_mask=dec.anchors.clone(),dec.valid_mask.clone()
            actual=416 if side==400 else 800
            enc.eval_spatial_size=[actual,actual]
            enc._reset_parameters()  # This encoder method only rebuilds sine/cosine positions.
            dec.eval_spatial_size=[actual,actual]
            dec.anchors,dec.valid_mask=dec._generate_anchors()
            assert signature==[(n,p.data_ptr(),p._version,tuple(p.shape)) for n,p in net.named_parameters()]
            same=None
            if actual==800:
                same=all(torch.equal(old_pos[idx],getattr(enc,f'pos_embed{idx}')) for idx in enc.use_encoder_idx)
                same=same and torch.equal(old_anchors,dec.anchors) and torch.equal(old_mask,dec.valid_mask)
                assert same
            if smoke:
                save(out.with_suffix('.cache_check.json'),dict(at=now(),input_side=actual,weights_unchanged=True,static800_cache_exactly_equal=same))

        else:
            from ultralytics import YOLO
            net=YOLO(str(wt));net.set_classes(words)
        target=out.with_suffix('.json');assert not target.exists()
        part=out.with_suffix('.json.part');cover=[];total=0
        with part.open('x') as f:
            f.write('[')
            for off in range(0,len(ims),8):
                batch=ims[off:off+8];xs=[cv2.imread(str(dr/x['file_name'])) for x in batch]
                if k=='itc':
                    if side==400:xs=[cv2.copyMakeBorder(x,8,8,8,8,cv2.BORDER_CONSTANT,value=(128,128,128)) for x in xs]
                    inp=torch.from_numpy(np.stack([cv2.cvtColor(x,cv2.COLOR_BGR2RGB) for x in xs])).permute(0,3,1,2).contiguous().cuda().float()/255
                    with torch.no_grad():
                        y=net(inp,None,[words]*len(xs));z=y['pred_logits']
                        assert z.shape[1]==500 and z.shape[2] in (20,21) and torch.isfinite(z).all()
                        y['pred_logits']=z[:,:,:20]
                        p=post(y,torch.full((len(xs),2),float(416 if side==400 else side),device='cuda'))
                        boxes=[torch.cat([v['boxes'],v['scores'][:,None],v['labels'][:,None]],1).cpu().tolist() for v in p]
                else:
                    opts=read(D/'dev/input.json')['yolo'];opts['imgsz']=416 if side==400 else 800
                    # YOLO requires stride-32 tensors. Retain 400 content pixels with 8px gray borders.
                    if side==400:xs=[cv2.copyMakeBorder(x,8,8,8,8,cv2.BORDER_CONSTANT,value=(128,128,128)) for x in xs]
                    pred=net.predict(xs,**opts)
                    assert all(r.orig_shape==((416,416) if side==400 else (800,800)) for r in pred)
                    boxes=[r.boxes.data.cpu().tolist() for r in pred]
                block=[]
                for im,bb in zip(batch,boxes):
                    assert len(bb)<=300
                    cover.append([im['id'],im['file_name'],len(bb)])
                    shift=8 if side==400 else 0
                    for l,t,r,b,s,c in bb:
                        assert 0<=c<20 and c==int(c)
                        block.append(dict(image_id=im['id'],category_id=int(c)+1,score=s,bbox=[l-shift,t-shift,r-l,b-t]))
                if total and block:f.write(',')
                f.write(json.dumps(block,allow_nan=False,separators=(',',':'))[1:-1]);total+=len(block)
                if off%400==0:print(now(),split,k,mode,off,total,flush=True)
            f.write(']')
        part.rename(target)
    save(out.with_suffix('.ok'),dict(at=now(),seconds=time.monotonic()-start,prediction=str(target),sha=sha(target),covered=cover,
         weights=sha(wt),gt=sha(dr/'val.json'),plan=sha(A/'PLAN.json'),script=sha(__file__),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),smoke=smoke,
         input_side=416 if k in ['yolo','itc'] and side==400 else side,content_side=side,low_resolution_side=400,transform=mode))
    print(now(),'INFERENCE_DONE',split,k,mode,flush=True)

def score(split,k,mode):
    import pickle,collections,contextlib,io,ctypes as ct
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    out=dest(split,k,mode);info=read(out.with_suffix('.ok'));p=P(info['prediction']);assert sha(p)==info['sha']
    dr=folder(split,mode);gt=read(dr/'val.json');assert info['gt']==sha(dr/'val.json')
    n=len(gt['images']);words=[c['name'] for c in gt['categories']]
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
                c=int(c)+1;bycat[c].append(dict(image_id=im['id'],category_id=c,score=s,bbox=[l,t,r-l,b-t]));cover[im['id']]+=1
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
    verify_plan();design=read(D/'design.json');q=list(itertools.combinations(range(20),5))
    Q=np.zeros((len(q),20))
    for i,ss in enumerate(q):Q[i,list(ss)]=.2
    assert len(q)==15504
    base=np.stack([np.load(D/f'dev/{k}800.score.npz')['ap'][0] if k!='itc' else np.load(I/'dev/itc800.score.npz')['ap'][0] for k in MODELS],axis=-1)
    files={};decisions={}
    for mode in MODES:
        x=np.stack([np.load(dest('dev',k,mode).with_suffix('.ap.npz'))['ap'][0] for k in MODELS],axis=-1)
        for count in [2,3,4]:
            a=base[:,:count];b=x[:,:count];default=int(np.argmax(a.mean(0)))
            task=Q@b;chosen=np.argmax(task,axis=1)
            decisions[f'{count}_{mode}']=dict(default=default,target_global=int(np.argmax(b.mean(0))),chosen=chosen.tolist(),mean_ap=b.mean(0).tolist(),dev_gain=float((task[np.arange(len(q)),chosen]-task[:,default]).mean()))
        for k in MODELS:
            for suffix in ['.ok','.ap.npz','.score.json']:
                p=dest('dev',k,mode).with_suffix(suffix);files[str(p.relative_to(A))]=sha(p)
    for name in ['PLAN.json','geometry.py','controller.py','inputs.json']:files[name]=sha(A/name)
    save(A/'dev_lock.json',dict(at=now(),files=files,decisions=decisions,diagnostic_already_observed_test=True,tie='numpy argmax in lft,zs,yolo,itc order',inventories=q))
    (A/'dev_lock.sha256').write_text(sha(A/'dev_lock.json'))
    print(now(),'DEV_LOCKED',sha(A/'dev_lock.json'),flush=True)

def summarize():
    lock=read(A/'dev_lock.json');q=lock['inventories'];Q=np.zeros((len(q),20))
    for i,ss in enumerate(q):Q[i,ss]=.2
    result={}
    for mode in MODES:
        x=np.stack([np.load(dest('test',k,mode).with_suffix('.ap.npz'))['ap'] for k in MODELS],axis=-1)
        assert x.shape==(2001,20,4)
        for count in [2,3,4]:
            d=lock['decisions'][f'{count}_{mode}'];chosen=np.array(d['chosen']);g=d['default'];z=Q@x[0,:,:count]
            gains=z[np.arange(len(q)),chosen]-z[:,g];sw=chosen!=g
            coeff=Q.T@(np.eye(count)[chosen]-np.eye(count)[np.full(len(q),g)])/len(q)
            boot=np.einsum('bij,ij->b',x[1:,:,:count],coeff)
            np.testing.assert_allclose(np.sum(x[0,:,:count]*coeff),gains.mean(),atol=1e-10)
            result[f'{count}_{mode}']=dict(models=MODELS[:count],test_ap=x[0,:,:count].mean(0).tolist(),dev=d['mean_ap'],default=MODELS[g],target_global=MODELS[d['target_global']],gain=float(gains.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),switches=int(sw.sum()),harmful=int(((gains< -1e-10)&sw).sum()),dev_gain=d['dev_gain'])
    save(A/'geometry_results.json',dict(at=now(),diagnostic=True,results=result))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    os.chdir(A)
    action=sys.argv[1]
    if action=='prepare':prepare()
    elif action=='infer':infer(*sys.argv[2:5],smoke='smoke' in sys.argv)
    elif action=='score':score(*sys.argv[2:5])
    elif action=='lock':lock()
    elif action=='summarize':summarize()
