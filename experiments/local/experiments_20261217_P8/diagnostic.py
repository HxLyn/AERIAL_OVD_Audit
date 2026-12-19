"""Post hoc description of the locked switches and observed global vs inventory advantage."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'experiments_20261217_P6P7'))
from analyze import load, locked, dump, np, csv, same, MODELS, itertools, win

def stats(a):
    assert a.shape==(2001,) and np.all(np.isfinite(a))
    lo,hi=np.quantile(a[1:],[.025,.975])
    return dict(value=a[0],lo=lo,hi=hi)

for vis in [False,True]:
    words,D,T,r=load(vis); draws=np.load(r/'draws.npz'); rows=[]
    with (r/'sizes.csv').open() as f: sizes=list(csv.DictReader(f))
    for scale,ap in T.items():
        for pool in (3,4):
            g=int(win(D[800][:,:pool].mean(0))); y=ap[:,:,:pool].mean(1)
            gap=y.max(1)-y[:,g]; O=draws[f'{pool}_{scale}_O']; extra=O-gap
            assert extra.min()>-1e-9
            trend=[float(x['O']) for x in sizes if int(x['pool'])==pool and int(x['scale'])==scale]
            assert np.max(np.diff(trend))<1e-9
            same(trend[-1],gap[0]); same(trend[4],O[0]); same(extra+gap,O)
            for label,v in [('test_global_minus_default',gap),('inventory_over_test_global',extra),('total_opportunity',O)]:
                rows.append(dict(scale=scale,pool=pool,default=MODELS[g],test_global=MODELS[int(win(y[0]))],term=label,**stats(v)))
    dump(r/'opportunity_sources.csv',rows)
    print(vis,*[x for x in rows if x['scale']==400 and x['pool']==4],sep='\n')

# The switches are determined by validation data alone. Check the exact lock, not just the count.
g,w=locked(True)[4,400,5]; ids=list(itertools.combinations(range(10),5)); assert g==2 and len(w)==len(ids)==252
with (r/'changes.csv').open() as f: ref={x['inventory']:float(x['B']) for x in csv.DictReader(f)}
results=[]; changes=[]
for q,m in zip(ids,w):
    if m==g:continue
    assert m==3
    name='|'.join(words[i] for i in q); a=(T[400][:,q,m]-T[400][:,q,g]).mean(1)
    same(a[0],ref.pop(name));changes.append(a);results.append(dict(inventory=name,**stats(a)))
assert not ref and len(changes)==4
subset=np.mean(changes,0);overall=subset*len(changes)/len(w);same(overall,draws['4_400_B'])
for key,v in [('switched_only',subset),('all_252',overall)]:results.append(dict(inventory=key,**stats(v)))
dump(r/'switch_intervals.csv',results);print(*results,sep='\n')
