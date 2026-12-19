from pathlib import Path
import numpy as np, csv, json, sys, hashlib, os
os.chdir(Path(__file__).resolve().parent)
R=Path('results');E=Path('../review/R9_TWO_SEEDS_20261217/evidence');H=Path('../R9_preview_20261215_seed1/evidence');new=E/'new'
# Independent precision-envelope implementation. Includes all FPs, even after last TP.
rec=np.linspace(0,1,101)
def ap(a,ng,w):
    n=w@ng
    if n==0:return np.nan
    use=w[a[0]]>0;v=w[a[0,use]];tp=a[1,use];ig=a[2,use] if len(a)>2 else np.zeros_like(tp);ans=0.
    for t in range(10):
        valid=(ig&(1<<t))==0
        count=np.cumsum(v[valid]);pos=np.cumsum(v[valid]*((tp[valid]>>t)&1))
        prec=np.maximum.accumulate((pos/count)[::-1])[::-1]
        ans+=np.append(prec,0)[np.searchsorted(pos/n,rec)].mean()*10
    return ans

def check(actual,expected):np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-8,equal_nan=True)
rows=list(csv.DictReader(open(new/'strata.csv')));p=np.array([r['parent'] for r in rows]);g=np.array([r['stratum'] for r in rows]);low=np.array([int(r['gt']) for r in rows])<=16
rng=np.random.default_rng(20261213);W={};gt=dict(np.load(R/'gt.npz'));C8=[1,2,4,5,6,8,10,11];C9=C8+[15];p4='--p4' in sys.argv
for k in ['full','fine','mid','coarse']:
    m=(g==k) if k!='full' else np.ones(len(p),bool);cl,ix=np.unique(p[m],return_inverse=True);n=len(cl);w=rng.multinomial(n,np.full(n,1/n),size=2000);weight=np.zeros((3,len(p)),int);weight[0,m]=1;weight[1:,m]=w[[0,-1]][:,ix];W[k]=weight
n3=n4=0
for s in (1,2):
    for d in (0,1):
        for u in (640,800,1280):
            tag=f'd{d}s{s}_{u}';z=dict(np.load((H if s==1 else E)/f'stats/{tag}.npz'));a=dict(np.load(R/f'p3/{tag}.npz'));check(z['ngt'],gt['all'])
            for k in a:
                if k in ('linked','missing'):w=W['full']*((g=='missing')==(k=='missing'));cs=C9
                else:
                    key,sub=k.split('_');w=W[key]*(low==(sub=='low'));cs=C8
                for c in cs:
                    for i in ([0,1,-1] if c==4 else [0]):
                        check(ap(z[f'c{c}_100'],gt['all'][c-1],w[i]),a[k][i,c-1]);n3+=1
            print(tag,'P3 checks',n3,flush=True)
            if p4 and u!=640:
                area=dict(np.load(R/f'area/{tag}.npz'));ref=dict(np.load(R/f'p4/{tag}.npz'));check(area['all'],json.loads((E/f'stats/{tag}.json').read_bytes())['100']['by_id'])
                for k in 'SML':
                    for c in range(1,19):
                        for i in ([0,1,-1] if c in (1,2,8) else [0]):
                            check(ap(area[k+str(c)],gt[k][c-1],W['full'][i]),ref[k][i,c-1]);n4+=1
                print(tag,'P4 checks',n4,flush=True)
print('PASS: P3 values checked',n3,'P4 values checked',n4)
