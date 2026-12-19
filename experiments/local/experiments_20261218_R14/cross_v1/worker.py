from base import *

def infer(split,k,mode,smoke=False):
    plan=verify();m,q=mode.split('_');ids=plan['groups'][q]
    assert split in ['dev','test'] and k in MODELS and m in MODES
    if split=='test':
        assert sha(A/'dev_lock.json')==(A/'dev_lock.sha256').read_text().strip()
        for f,h in read(A/'dev_lock.json')['files'].items():assert sha(f)==h,f
    audit=read(G/'inputs.json')['splits'][split];dr=folder(split,m);gt=read(dr/'val.json')
    assert sha(dr/'val.json')==(audit['gt_source'] if m=='padded' else audit['gt'][m])
    ims=gt['images'][:2] if smoke else gt['images'];rows=audit['images']
    assert all(sha(dr/im['file_name'])==(row['source'] if m=='padded' else row['outputs'][m]) for im,row in zip(ims,rows))
    wt=WEIGHTS[MODELS.index(k)];assert sha(wt)==plan['weights'][k]
    words=[gt['categories'][i-1]['name'] for i in ids];assert words==[plan['names'][i-1] for i in ids]
    out=dest(split,k,mode,smoke);out.parent.mkdir(parents=True,exist_ok=True)
    if out.with_suffix('.ok').exists():
        info=read(out.with_suffix('.ok'));assert info['plan'] in [sha(A/'PLAN.json')]+verify()['accepted_prior_plans'] and sha(info['prediction'])==info['sha'];return
    start=time.monotonic();side=400 if m=='native400' else 800
    print(now(),'INFER',split,k,mode,words,smoke,flush=True)
    if k in ['lft','zs']:
        from mmengine.config import Config
        cfg=Config.fromfile(str(D/f'cfg/{k}400.py'))
        data=cfg.test_dataloader.dataset
        data.data_root=str(dr)+'/'
        next(v for v in data.pipeline if v.type=='R5Text').words=words
        data.pipeline=[v for v in data.pipeline if v.type!='FixScaleResize']
        assert [v.type for v in data.pipeline]==['LoadImageFromFile','LoadAnnotations','R5Text','PackDetInputs']
        data.pipeline.insert(-1,dict(type='R13IdentityGeometry'))
        cfg.custom_imports.imports.append('r13geometrymeta')
        if smoke:
            small=copy.deepcopy(gt);small['images']=ims;present={x['id'] for x in ims}
            small['annotations']=[x for x in gt['annotations'] if x['image_id'] in present]
            f=out.with_suffix('.gt.json');save(f,small);data.ann_file=str(f)
        target=out.with_suffix('.pkl');assert not target.exists()
        cfg.test_evaluator.out_file_path=str(target);cfg.work_dir=str(out)+'.work'
        cf=out.with_suffix('.py');cfg.dump(str(cf))
        cmd=[PY_DINO,'tools/test.py',str(cf),str(wt),'--work-dir',cfg.work_dir]
        env=dict(os.environ,PYTHONPATH='.'+os.pathsep+str(R)+os.pathsep+str(G))
        subprocess.run(cmd,cwd=C/'mmdetection_lae',env=env,check=True)
        import pickle
        pred=pickle.load(target.open('rb'));assert len(pred)==len(ims)
        for im,p in zip(ims,pred):
            assert p['img_id']==im['id'] and tuple(p['ori_shape'])==tuple(p['img_shape'])==(side,side)
            assert list(p['text'])==words and len(p['pred_instances']['scores'])<=300
            pr=p['pred_instances'];labels=np.asarray(pr['labels'])
            assert np.all((labels>=0)&(labels<len(ids))) and all(np.isfinite(np.asarray(pr[v])).all() for v in ('scores','bboxes'))
        cover=[[im['id'],im['file_name'],len(p['pred_instances']['scores'])] for im,p in zip(ims,pred)]
    else:
        net,post=build(k);resize_cache(net,416 if side==400 else 800)
        if k=='ota':
            tokens=net.backbone.tokenizer(words).tolist();ref=read(O/'reference_tokens.json')
            assert [[v for v in row if v!=0] for row in tokens]==[ref[i-1] for i in ids]
        target=out.with_suffix('.json');assert not target.exists()
        part=out.with_suffix('.json.part');cover=[];total=0
        with part.open('x') as f:
            f.write('[')
            for off in range(0,len(ims),8):
                batch=ims[off:off+8];paths=[dr/im['file_name'] for im in batch]
                boxes=batch_predict(k,net,post,paths,words,side);block=[]
                shift=8 if side==400 else 0
                for im,bb in zip(batch,boxes):
                    cover.append([im['id'],im['file_name'],len(bb)])
                    for l,t,r,b,s,c in bb:
                        assert c==int(c) and 0<=s<=1
                        block.append(dict(image_id=im['id'],category_id=ids[int(c)],score=s,bbox=[l-shift,t-shift,r-l,b-t]))
                if total and block:f.write(',')
                f.write(json.dumps(block,allow_nan=False,separators=(',',':'))[1:-1]);total+=len(block)
                if off%400==0:print(now(),split,k,mode,off,total,flush=True)
            f.write(']')
        part.rename(target)
    save(out.with_suffix('.ok'),dict(at=now(),prediction=str(target),sha=sha(target),covered=cover,weights=sha(wt),
        gt=sha(dr/'val.json'),seconds=time.monotonic()-start,plan=sha(A/'PLAN.json'),script=sha(__file__),
        queried_ids=ids,words=words,smoke=smoke,gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    print(now(),'INFERENCE_DONE',split,k,mode,flush=True)

def score(split,k,mode):
    import pickle,collections,contextlib,io,ctypes as ct
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    out=dest(split,k,mode);info=read(out.with_suffix('.ok'));p=P(info['prediction']);assert sha(p)==info['sha']
    m,q=mode.split('_');dr=folder(split,m);gt=read(dr/'val.json');assert info['gt']==sha(dr/'val.json')
    n=len(gt['images']);ids=read(A/'PLAN.json')['groups'][q];words=[gt['categories'][i-1]['name'] for i in ids]
    if out.with_suffix('.score.json').exists():
        assert sha(out.with_suffix('.ap.npz'))==read(out.with_suffix('.score.json'))['npz'];return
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
    X.fill(0)
    official=[0.]*20
    for c in ids:
        det=[d for d in bycat.pop(c) if min(d['bbox'][2:])>0]
        with contextlib.redirect_stdout(io.StringIO()):
            co=COCO();co.dataset=dict(images=gt['images'],categories=gt['categories'],annotations=[g for g in gt['annotations'] if g['category_id']==c]);co.createIndex()
            if det:dt=co.loadRes(det)
            else:dt=COCO();dt.dataset=dict(images=gt['images'],categories=gt['categories'],annotations=[]);dt.createIndex()
            ev=COCOeval(co,dt,'bbox');pa=ev.params;pa.catIds=[c];pa.maxDets=[100];pa.areaRng=pa.areaRng[:1];pa.areaRngLbl=['all'];ev.evaluate();ev.accumulate()
            precision=ev.eval['precision'];assert np.all(precision>=0);official[c-1]=precision.mean()*100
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
    save(out.with_suffix('.score.json'),dict(at=now(),ap=official,ids=ids,mean=float(np.mean([official[i-1] for i in ids])),prediction=info['sha'],gt=info['gt'],weights=hashlib.sha256(W).hexdigest(),n=n,draws=len(W)-1,npz=sha(out.with_suffix('.ap.npz'))))



if __name__=='__main__':
    if sys.argv[1]=='infer':infer(*sys.argv[2:5],smoke='smoke' in sys.argv)
    else:score(*sys.argv[2:5])

