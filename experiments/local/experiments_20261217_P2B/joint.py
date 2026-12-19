from pathlib import Path
import numpy as np, csv,hashlib,json,yaml
from fetch import fetch
E=Path('evidence');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda f:json.loads(Path(f).read_bytes())
sets=[];ref=None;rules=None;worst=0
for tag,seed in [('a',20261030),('b',20261031)]:
    p=E/tag;f=read(p/'finished.json');assert len(f['hashes'])==31
    if tag=='a':assert f==read('../experiments_20261217_P2A/evidence/verified_182840/finished.json')
    for k,h in f['hashes'].items():
        local=p/Path(k).relative_to('/opt/aerial-audit/LAE-DINO-clean/_p2'+tag+'_20261217');
        if local.is_file():assert sha(local)==h
    info=read(p/'inputs.json');assert info['params'].pop('seed')==seed
    for k in ['files','created']:info.pop(k)
    if ref is None:ref=info
    else:assert ref==info
    data={}
    for s in [640,960]:
        d=p/str(s);v=read(d/'trained.json');assert sha(d/'fit2/args.yaml')==v['args'] and sha(d/'fit2/results.csv')==v['metrics']
        cfg=yaml.safe_load((d/'fit2/args.yaml').read_text(encoding='utf8'));assert cfg.pop('seed')==seed and cfg.pop('imgsz')==s
        for key in ['data','project','save_dir']:cfg.pop(key,None)
        if rules is None:rules=cfg
        else:assert rules==cfg
        assert [int(r['epoch']) for r in csv.DictReader(open(d/'fit2/results.csv'))]==list(range(1,33))
        for u in [640,800,1280]:
            stem=p/'stats'/f'y{s}_{u}';a=np.load(stem.with_suffix('.npz'))['full100'];assert a.shape==(2001,18)
            details=read(stem.with_suffix('.json'));err=np.abs(a[0]-details['by_id']).max();assert err<=1e-8
            worst=max(err,worst);data[s,u]=a
    sets.append(data)
for key in sets[0]:assert np.array_equal(np.isfinite(sets[0][key]),np.isfinite(sets[1][key]))
sets.append({k:(v+sets[1][k])/2 for k,v in sets[0].items()});rows=[];perclass=[]
for z,(name,data) in enumerate(zip(['20261030','20261031','equal_mean'],sets)):
    for c in range(18):
        g=[data[960,u][0,c]-data[640,u][0,c] for u in [640,800,1280]]
        perclass.append(dict(seed=name,id=c+1,category=ref['names'][c],G640=g[0],G800=g[1],G1280=g[2],J=g[2]-g[1]))
    for label,c in [('C16',list(range(15))+[16]),('C18',list(range(18)))]:
        vals={f'Y{s}_{u}':a[:,c].mean(1) for (s,u),a in data.items()}
        for u in [640,800,1280]:vals[f'G{u}']=vals[f'Y960_{u}']-vals[f'Y640_{u}']
        vals['J']=vals['G1280']-vals['G800'];mask=np.isfinite(vals['J'][1:]);count=int(mask.sum())
        cross=int((mask&(vals['G800'][1:]<0)&(vals['G1280'][1:]>0)).sum())
        if z<2:
            raw=read(E/'ab'[z]/'stats/summary.json')[label];assert raw['negative_to_positive']==cross
        for k,a in vals.items():
            assert np.array_equal(np.isfinite(a[1:]),mask)
            lo,hi=np.quantile(a[1:][mask],[.025,.975]) if count>=1900 else (None,None)
            if z<2:
                assert abs(raw[k]['value']-a[0])<1e-10 and raw[k]['valid']==count
                if count>=1900:np.testing.assert_allclose(raw[k]['ci'],[lo,hi],atol=1e-10,rtol=0)
                else:assert raw[k]['ci'] is None
            rows.append(dict(seed=name,classes=label,metric=k,value=a[0],valid=count,lo=lo,hi=hi,neg_to_pos=cross if k=='J' else None))
            if k in ('J','G800','G1280'):print(name,label,k,a[0],lo,hi,count,cross)
for fn,tab in [('joint.csv',rows),('perclass.csv',perclass)]:
    with open(fn,'w',newline='') as out:w=csv.DictWriter(out,fieldnames=list(tab[0]));w.writeheader();w.writerows(tab)
Path('verification.json').write_text(json.dumps(dict(max_error=worst,files={f:sha(f) for f in ['joint.csv','perclass.csv','evidence/a/finished.json','evidence/b/finished.json','joint.py']}),indent=2))
