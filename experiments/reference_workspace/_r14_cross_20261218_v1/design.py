from base import *
def legacy(split,k,m,q):
    if m=='padded' and q in ('q0','q1','q2','q3') and k in MODELS[:2]:return S/split/f'{k}_{q}.ap.npz'
    if q!='full':return
    if m=='padded':
        if split=='dev' and k in ('lft','zs','itc'):return None
        if k=='ota':return O/split/'ota400.ap.npz'
        return (I/split/'itc400.score.npz') if k=='itc' else D/split/f'{k}400.score.npz'
    if m=='ref':
        if k=='ota':return O/split/'ota800.ap.npz'
        if k=='itc':return I/split/'itc800.score.npz'
        return D/split/f'{k}800.score.npz'
    if k=='ota':return None
    return G/split/f'{k}_{m}.ap.npz'
def getfile(split,k,m,q):
    return legacy(split,k,m,q) or dest(split,k,m+'_'+q).with_suffix('.ap.npz')
def freeze():
    groups=read(S/'PLAN.json')['groups'];rng=np.random.default_rng(20261218014)
    for block in range(2):
        while True:
            x=rng.permutation(np.arange(1,21)).reshape(4,5)
            add=[sorted(r.tolist()) for r in x]
            if not any(row in groups.values() for row in add):break
        for row in add:groups['q'+str(len(groups))]=row
    assert len(groups)==12 and all(sum(i in r for r in groups.values())==3 for i in range(1,21))
    groups['full']=list(range(1,21))
    names=read(D/'dev/input.json')['words']
    inputs=read(G/'inputs.json');ota=read(O/'PLAN.json')
    hs=inputs['weights'];weights=dict(zip(MODELS,[hs[0],hs[1],hs[3],ota['assets']['OTA-Det-L.pth']]))
    for k,p in zip(MODELS,WEIGHTS):assert sha(p)==weights[k],k
    tasks=[];tasks_by_split={}
    for split in ['dev','test']:
        tasks_by_split[split]=[]
        for m,q,k in itertools.product(MODES,groups,MODELS):
            if legacy(split,k,m,q) is None:tasks_by_split[split].append([k,m+'_'+q])
    tasks=sorted({tuple(v) for rows in tasks_by_split.values() for v in rows})
    assert len(tasks_by_split['dev'])==141 and len(tasks_by_split['test'])==138 and len(tasks)==141
    reuse={}
    for split in ['dev','test']:
        audit=inputs['splits'][split]
        n=586 if split=='dev' else 11738
        W=np.ones((1,n),np.uint8) if split=='dev' else np.ascontiguousarray(np.load(D/'test/draws.npy')[:2001])
        for m in MODES:
            gt=read(folder(split,m)/'val.json')
            assert [r['id'] for r in gt['images']]==list(range(n))
            assert [c['name'] for c in gt['categories']]==names
        for m,q,k in list(itertools.product(MODES,groups,MODELS))+([('ref','full',k) for k in MODELS] if split=='dev' else []):
            p=legacy(split,k,m,q)
            if not p:continue
            f=P(str(p).replace('.ap.npz','.score.json').replace('.score.npz','.score.json'))
            j=read(f);assert j['npz']==sha(p),p
            if m!='ref':assert j['gt']==(audit['gt_source'] if m=='padded' else audit['gt'][m]),p
            if 'weights' in j:assert hashlib.sha256(W).hexdigest()==j['weights'],p
            if q!='full':
                info=read(S/split/f'{k}_{q}.ok')
                assert info['queried_ids']==groups[q] and info['weights']==weights[k]
            ap=np.load(p)['ap'][:len(W)]
            assert ap.shape==(len(W),20) and np.isfinite(ap).all()
            np.testing.assert_allclose(j['ap'],ap[0],atol=1e-7)
            reuse[str(p)]=j['npz']
    helpers=[G/'inputs.json',R/'r5text.py',G/'r13geometrymeta.py',I/'itc.py',O/'adapter.py',O/'reference_tokens.json',D/'ap.so',D/'test/draws.npy',D/'cfg/lft400.py',D/'cfg/zs400.py']
    for f,h in ota['helpers'].items():assert sha(f)==h
    plan=dict(at=now(),scope='Exploratory DIOR, previously inspected. Unknown upstream exposure. Conditional on matched lists and locked decisions.',
      names=names,groups=groups,seed=20261218014,design='R13 partition then two independent seeded permutations in blocks of five, no duplicate lists. Each class occurs three times. Equal weights.',
      models=MODELS,weights=weights,geometry=MODES,queries=['full20 score five','rerun five score five'],
      preprocessing='R13 images. Padded 800, native crop 400, Lanczos4 upsample 800. ITC and OTA native crop uses 8 gray pixels each edge, subtract offset. OTA ImageNet normalization.',
      selection='Max dev AP per list, ties within 1e-10 use first. Baselines full 800 global, geometry-specific full20 and geometry/query-specific mean over 12 lists. Freeze before new test inference.',
      statistics='2000 paired test group draws. Report 12 matched inventories, original four and additional eight separately, full-query census as context. Report selection gain, prompt and geometry contrasts and interaction.',
      budget='4 idle RTX3090, ~40 GPU hours, 4 parallel CPU scorers, no training, no downloads. Estimated <200 GiB new output.',
      tasks=tasks,tasks_by_split=tasks_by_split,reuse=reuse,accepted_prior_plans=[(A/'PLAN_v1.sha256').read_text().strip()],
      deviations=['R14 v1 legacy full-query reference used the earlier 586-image folder for baseline selection. That folder differs in image content from the original development split. Preserve v1 logs and outputs as diagnostic only. Corrected v2 reruns the three missing padded full-query development predictions on the same images as the crossed development runs, and reruns all geometry-specific OTA full-query cells.'],
      code={str(p):sha(p) for p in list(A.glob('*.py'))+helpers})
    save(A/'PLAN.json',plan);(A/'PLAN.sha256').write_text(sha(A/'PLAN.json'));print(now(),'FROZEN',len(tasks),len(reuse),groups)
if __name__=='__main__':freeze()

