"""Local audit of P1 v1.1 held-out results. Reads matched records, not raw detections."""
from pathlib import Path
import csv, hashlib, itertools, json
import numpy as np

ROOT = Path(__file__).resolve().parent
R = ROOT / 'results'
T = R / 'test'
DESIGN = ROOT.parent / 'experiments_20261215_R9_DIOR' / 'design.json'
D = json.loads(DESIGN.read_text('utf-8'))
B = D['bootstrap']['draws']
EPS = D['tie_epsilon_ap']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(p):
    with p.open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def sealed(name):
    p = T / (name + '.json')
    assert sha(p) == p.with_suffix('.sha256').read_text().split()[0], p
    return json.loads(p.read_text())


def draws():
    rows = list(table(R/'groups11.csv'))
    grp = np.array([int(r['group']) for r in rows])
    keep = np.array([r['screened']=='1' for r in rows])
    w = np.load(T/'draws.npy', mmap_mode='r')
    assert w.shape == (2*B+3, 11738) and np.all(w[0]==1)
    assert w[B+1].sum()==11719 and np.array_equal(w[B+2],keep)
    assert np.unique(grp).size == 11725 and keep.sum()==11687
    assert not w[B+3:,~keep].any()
    for offset, size in [(1,11725), (B+3,11687)]:
        rng = np.random.Generator(np.random.PCG64(D['bootstrap']['test_seed']))
        for i in range(B):
            counts = np.bincount(rng.integers(size,size=size), minlength=size)
            row = w[offset+i]
            if offset==1:
                assert np.array_equal(row,counts[grp])
            else:
                assert np.array_equal(row[keep],counts)
    return w


def ap_from_matches(matches, n_gt, weight):
    # Replay the weighted ranked list, skipping all zero-multiplicity entries.
    idx, bits = matches
    mult = weight[idx].astype(np.int64)
    valid = mult > 0
    mult = mult[valid]
    rank = mult.cumsum()
    truth = int(n_gt @ weight.astype(np.int64))
    assert truth > 0
    levels = np.linspace(0,1,101)
    values = []
    bits = bits[valid]
    for t in range(10):
        tp = (mult * ((bits >> t) & 1)).cumsum()
        precision = np.maximum.accumulate((tp/rank)[::-1])[::-1]
        values.append(np.r_[precision,0.0][np.searchsorted(tp/truth,levels)])
    return 100*np.mean(values)


def scores(tag, w):
    s = json.loads((T/f'{tag}.score.json').read_text())
    p = T/f'{tag}.score.npz'
    assert s['npz']==sha(p) and s['images']==11738 and s['nGT']==124440
    assert s['tag']==tag and s['invalid']==0 and s['max_export']<=300
    assert s['pred'] in sealed('exports')['files'].values()
    assert s['gt'] in sealed('input')['files'].values()
    worst = 0.
    with np.load(p) as z:
        a, ng = z['ap'], z['ngt']
        assert a.shape==(len(w),20) and ng.sum()==124440
        np.testing.assert_allclose(a[0],s['ap'],atol=1e-8,rtol=0)
        for c in range(20):
            matches = z[str(c+1)]
            for i in (0,1,B+1,B+2,2*B+2):
                v = ap_from_matches(matches,ng[c],w[i])
                worst = max(worst,abs(v-a[i,c]))
    assert worst<1e-8, (tag,worst)
    return a,worst


def main():
    assert (R/'status').read_text().strip().endswith(' COMPLETE')
    final = sealed('final')
    for name, h in final['files'].items():
        p = R/name if (R/name).is_file() else ROOT/name
        assert sha(p)==h, p
    assert sha(DESIGN)==sealed('input')['files']['design.json']
    lock = R/'dev/lock.json'
    assert sha(lock)=='1403ddd211eb63fcc072f355d3c37f803d1c13116c80cd49f3405d37d5588b9c'
    assert sha(R/'dev/decisions.csv')==json.loads(lock.read_text())['files']['dev/decisions.csv']
    analysis = json.loads((T/'analysis.json').read_text())
    assert analysis['primary']==final['primary']
    w = draws()
    errors, x = {}, {}
    for u in D['content']:
        for model in ('lft','zs','yolo'):
            tag = f'{model}{u}'
            x[tag],errors[tag] = scores(tag,w)
        np.testing.assert_allclose([x[f'{m}{u}'][0].mean() for m in ('lft','zs','yolo')],analysis['test_ap'][str(u)],atol=1e-9,rtol=0)
    tasks = list(itertools.combinations(range(1,21),5))
    decisions = {r['task']:r for r in table(R/'dev/decisions.csv') if r['pool']=='3' and r['content']=='400'}
    rows = [decisions['-'.join(map(str,q))] for q in tasks]
    assert all(r['Global']=='L-ft' and r['Task-aware'] in ('ZS','L-ft') for r in rows)
    switch = np.array([r['Task-aware']=='ZS' for r in rows])
    assert switch.sum()==3479 and len(rows)==15504
    subsets = np.array(tasks)-1
    result = dict(final_sha256=sha(T/'final.json'), verified_files=len(final['files']), verified_draws=2*B,
                  sampled_class_ap_checks=len(errors)*100, worst_abs_error=max(errors.values()))
    for key, start in [('primary',0),('screened_sensitivity',B+2)]:
        # Explicitly average the switched tasks on each draw; other tasks add zero.
        delta = (x['zs400']-x['lft400'])[start:start+B+1]
        switched = subsets[switch]
        gain = np.array([d[switched].mean(axis=1).sum()/len(tasks) for d in delta])
        assert np.isfinite(gain).all() and analysis[key]['valid']==B
        ci = np.quantile(gain[1:],[.025,.975])
        np.testing.assert_allclose([gain[0],*ci],[analysis[key]['gain'],*analysis[key]['ci95']],atol=1e-10,rtol=0)
        diff = delta[0,switched].mean(axis=1)
        assert (diff < -EPS).sum()==analysis[key]['harmful']
        result[key] = dict(gain=float(gain[0]), ci95=ci.tolist(), switched_mean=float(diff.mean()),
                           positive=int((diff>EPS).sum()), negative=int((diff< -EPS).sum()),
                           tie=int((abs(diff)<=EPS).sum()), unchanged=len(tasks)-len(diff),
                           gain_over_one=int((diff>1).sum()),loss_over_one=int((diff< -1).sum()))
        app = 'tasks.csv' if start==0 else 'screened_tasks.csv'
        reported = {r['task']:r for r in table(T/app) if r['pool']=='3' and r['content']=='400' and r['rule']=='Task-aware'}
        for t,_,ids in D['tasks']:
            row = reported[t]
            assert row['chosen']==decisions[t]['Task-aware'] and row['global']=='L-ft'
            g = delta[:,np.array(ids)-1].mean(axis=1) if row['chosen']=='ZS' else np.zeros(B+1)
            np.testing.assert_allclose([g[0],*np.quantile(g[1:],[.025,.975])], [float(row[k]) for k in ('gain','lower','upper')],atol=1e-10,rtol=0)
    # Exploratory only: attribute the change in the fixed-rule contrast to classes.
    dev = []
    for tag in ('zs400','lft400'):
        path = f'dev/{tag}.score.npz'
        assert sha(R/path)==json.loads(lock.read_text())['files'][path]
        with np.load(R/path) as a:
            dev.append(a['ap'][0])
    d_dev = dev[0]-dev[1]
    d_test = x['zs400'][0]-x['lft400'][0]
    counts = np.bincount(switched.ravel(),minlength=20)
    contribution = counts*(d_test-d_dev)/(5*len(tasks))
    dev_gain = d_dev[switched].mean(axis=1).sum()/len(tasks)
    assert abs(contribution.sum()-(result['primary']['gain']-dev_gain))<1e-10
    with (R/'exploratory_class_decomposition.csv').open('w',encoding='utf-8',newline='') as f:
        out = csv.writer(f)
        out.writerow(['class','switched_occurrences','dev_zs_minus_lft','test_zs_minus_lft','gain_change_contribution'])
        out.writerows(zip(sealed('input')['words'],counts,d_dev,d_test,contribution))
    print(json.dumps(result,indent=2))
    (R/'independent_test.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
