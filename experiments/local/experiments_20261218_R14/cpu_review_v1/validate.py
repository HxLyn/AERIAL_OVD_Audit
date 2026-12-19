"""Independent checks of preserved exploratory outputs. Does not change inputs."""
from pathlib import Path
from collections import Counter
import csv, json, hashlib, itertools
import numpy as np
A=Path(__file__).resolve().parent
O=A/'output'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    plan=read(A/'PLAN.json')
    assert all(sha(p)==h for p,h in plan['inputs'].items())
    assert sha(A/'analyze.py')==plan['script_sha256']
    assert all(sha(O/p)==h for p,h in read(O/'VALIDATION.json')['outputs'].items())
    archive=next(p for p in plan['inputs'] if p.endswith('paired_ap.npz'))
    z=np.load(archive)
    names=['lft','zs','yolo','itc','ota']
    inv=np.asarray(list(itertools.combinations(range(20),5)))
    detail=rows(O/'inventory_decisions.csv')
    summary=rows(O/'candidate_pools.csv')
    thresholds=rows(O/'margin_thresholds.csv')
    assert len(summary)==16 and len(detail)==124032 and len(thresholds)==72
    max_point_error=0.; max_ci_error=0.
    for r in summary:
        pool=r['pool'].split('+'); side=int(r['side']); ids=[names.index(m) for m in pool]
        dev=z[f'dev{side}'][0][:,ids]; test=z[f'test{side}'][:,:,ids]
        ds=dev[inv].mean(axis=1)
        choice=np.argmax(ds>=ds.max(1)[:,None]-1e-10,axis=1)
        base_side=800 if r['baseline']=='dev800' else side
        bd=z[f'dev{base_side}'][0][:,ids].mean(axis=0)
        default=int(np.flatnonzero(bd>=bd.max()-1e-10)[0])
        assert pool[default]==r['default']
        ts=test[0][inv].mean(axis=1)
        gains=ts[np.arange(len(inv)),choice]-ts[:,default]
        error=abs(gains.mean()-float(r['gain'])); max_point_error=max(max_point_error,error)
        assert error<1e-10
        assert np.sum(choice!=default)==int(r['switches'])
        assert np.sum((choice!=default)&(gains < -1e-10))==int(r['harmful'])
        assert np.sum((choice!=default)&(gains > 1e-10))==int(r['helpful'])
        assert dict(Counter(pool[i] for i in choice))=={k:v for k,v in json.loads(r['selected']).items() if v}
        assert abs(float(r['opportunity'])-float(r['regret'])-float(r['gain']))<1e-10
        weights=np.zeros((20,len(pool)))
        for cats,m in zip(inv,choice):
            weights[cats,m]+=1/(5*len(inv)); weights[cats,default]-=1/(5*len(inv))
        draws=np.sum(test[1:]*weights[None,:,:],axis=(1,2))
        ci=np.quantile(draws,[.025,.975])
        max_ci_error=max(max_ci_error,float(np.max(np.abs(ci-[float(r['ci_low']),float(r['ci_high'])]))))
        assert max_ci_error<1e-9
        if r['baseline']=='dev800':
            rr=[x for x in detail if x['pool']==r['pool'] and int(x['side'])==side]
            assert len(rr)==len(inv)
            assert all(x['chosen']==pool[m] for x,m in zip(rr,choice))
            np.testing.assert_allclose([float(x['test_gain']) for x in rr],gains,atol=1e-10)
            adv=ds[np.arange(len(inv)),choice]-ds[:,default]
            for t in [x for x in thresholds if x['pool']==r['pool'] and int(x['side'])==side]:
                mask=adv>float(t['min_dev_gain'])+1e-10
                assert abs(np.where(mask,gains,0).mean()-float(t['gain']))<1e-10
    ds3=z['dev400'][0][:,:3][inv].mean(axis=1)
    ch3=np.argmax(ds3>=ds3.max(1)[:,None]-1e-10,axis=1)
    assert not np.any(ch3==2)
    pair=[r for r in detail if r['pool']=='lft+zs' and r['side']=='400']
    assert all(r['chosen']==names[m] for r,m in zip(pair,ch3))
    d=read(O/'density_details.json')
    for v in d['per_category'].values(): assert min(v['gt'])>0
    off=read(O/'official_xml_sensitivity.json')
    assert off['harmful']+off['helpful']==off['switches']
    result=dict(status='PASS',checks=['All original input, code and output SHA256 hashes match.',
        '16 pool/baseline effects and paired-bootstrap intervals independently reproduced.',
        'All 124032 detailed decisions and 72 threshold point effects verified.',
        'Removing YOLO leaves all original 15504 development decisions unchanged.',
        'Opportunity minus regret equals gain for every pool/baseline.',
        'All density groups retain all 20 categories.'],
        max_point_error=max_point_error,max_interval_error=max_ci_error,
        density_intervals='not computed',training_provenance='unresolved')
    (A/'INDEPENDENT_VALIDATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
