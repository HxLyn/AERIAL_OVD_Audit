from pathlib import Path
import csv
import math
from statistics import mean
root=Path(__file__).resolve().parents[1]
def records(name):
    with (root/'evidence'/(name+'_repeats.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
dior=records('dior')
assert len(dior)==1200 and all(r['default']==r['condition_default']=='lft' for r in dior)
dota=records('dota')
assert len(dota)==2400
means=lambda rs,key:mean(float(r[key]) for r in rs)
out=[]
with (root/'evidence/holdout_means.csv').open(encoding='utf8',newline='') as f:
    archived=list(csv.DictReader(f))
for seed in ('1','2'):
    for n in ('60','120','240'):
        rows=[r for r in dota if r['side']=='1280' and r['seed']==seed and r['dev_units']==n]
        assert len(rows)==200 and len({r['repeat'] for r in rows})==200
        assert all(int(r['evaluable_inventories'])==4368 for r in rows)
        full=[r for r in rows if int(r['missing_dev_categories'])==0]
        for r in rows:
            for ref,k in [('fixed_reference_test_ap','holdout_gain'),('fixed_condition_test_ap','holdout_gain_condition')]:
                assert abs(float(r['selection_test_ap'])-float(r[ref])-float(r[k]))<1e-9
        S,F0,Ft=[means(rows,k) for k in ['selection_test_ap','fixed_reference_test_ap','fixed_condition_test_ap']]
        vals=[S,F0,Ft,S-F0,S-Ft,Ft-F0]
        out.append([seed,n,*vals,len(full),means(full,'holdout_gain_condition')])
        line=f'{seed} & {n} & '+ ' & '.join([f'{v:.3f}' for v in vals[:3]]+[f'${v:+.3f}$' for v in vals[3:]])
        row=next(r for r in archived if r['seed']==seed and r['n_dev']==n)
        for key,value in zip(['S','F800','Ftheta','B800','Bcond','update'],vals):
            assert math.isclose(float(row[key]),value,rel_tol=0,abs_tol=1e-10),key
        assert int(row['complete_splits'])==len(full)
        assert math.isclose(float(row['Bcond_complete']),out[-1][-1],rel_tol=0,abs_tol=1e-10)
        print(seed,n,len(full),f"{out[-1][-1]:+.3f}")
(root/'qa').mkdir(exist_ok=True)
with (root/'qa/holdout_means.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['seed','n_dev','S','F800','Ftheta','B800','Bcond','update','complete_splits','Bcond_complete'])
    writer.writerows(out)
