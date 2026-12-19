import numpy as np, csv, json, ctypes as ct, sys, hashlib,time,os
from pathlib import Path
R=Path('../_r6_20261213'); job=sys.argv[1];assert job in ('p3','p4');out=Path(job);out.mkdir(exist_ok=True)
fn=ct.CDLL('./weighted.so').sample;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
rec=np.linspace(0,1,101);rng=np.random.default_rng(20261213)
D=json.loads((R/'new/design.json').read_bytes());rows=list(csv.DictReader(open(R/'new/strata.csv')));N=len(rows)
p=np.array([r['parent'] for r in rows]);s=np.array([r['stratum'] for r in rows]);low=np.array([int(r['gt']) for r in rows])<=D['median_density']
weights={}; names=['fine','mid','coarse']; common=D['common']; cells=D['density_classes']
for k in ['full',*names]:
    m=(s==k) if k!='full' else np.ones(N,bool);cl,idx=np.unique(p[m],return_inverse=True);W=np.zeros((2001,N),np.uint8);W[0,m]=1
    draw=rng.multinomial(len(cl),np.full(len(cl),1/len(cl)),size=2000);assert draw.max()<256;W[1:,m]=draw[:,idx];weights[k]=W
    print(k,len(cl),hashlib.sha256(W[:,m].tobytes()).hexdigest(),flush=True)

def score(a,b,m,W,do=True):
    ix=np.flatnonzero(m);inv=np.full(N,-1);inv[ix]=np.arange(len(ix));a=a[:,m[a[0]]];a[0]=inv[a[0]]
    if len(a)==2:a=np.vstack((a,np.zeros_like(a[0])))
    assert not (a[1]&a[2]).any() and np.max(a,initial=0)<65536 and np.max(a[1:],initial=0)<1024
    # No precision maximum can occur after the final true positive.
    a=np.ascontiguousarray(a[:,:np.max(np.flatnonzero(a[1]),initial=-1)+1],np.uint16);b=np.ascontiguousarray(b[m],np.int32)
    W=W if len(ix)==N else np.ascontiguousarray(W[:,m]);W=W if do else W[:1];x=np.empty(len(W));fn(a.shape[1],*W.shape,*[v.ctypes.data for v in (a,b,W,rec,x)]);return x

if job=='p4':
    gt=dict(np.load('gt.npz'));full=np.ones(N,bool)
    ids={k:[c for c in D['supported'] if gt[k][c-1].sum()>=20 and len(set(p[gt[k][c-1]>0]))>=10] for k in 'SML'};print(ids,flush=True)
for u in ([800,1280,640] if job=='p3' else [800,1280]):
 for seed in (1,2):
  for d in (0,1):
    tag=f'd{d}s{seed}_{u}';dest=out/(tag+'.npz');res={};print(tag,time.ctime(),flush=True)
    if job=='p3':
        z=dict(np.load(R/f'stats/{tag}.npz'));ref=dict(np.load(R/f'new/{tag}.npz'))
        assert np.array_equal(z['ngt'].sum(0),[int(r['gt']) for r in rows])
        for key,m,base,cs in [('linked',s!='missing','full',common),('missing',s=='missing','full',common)]+[(k+'_'+level,(s==k)&mask,k,cells) for k in names for level,mask in [('low',low),('high',~low)]]:
            arr=np.full((2001,18),np.nan)
            for c in cs:
                a=z[f'c{c}_100'];b=z['ngt'][c-1]; W=weights[base]
                if key in ['linked']+[k+'_low' for k in names] and c==4:
                    check=score(a,b,W[0]>0,W);np.testing.assert_allclose(check,ref[base+'100'][:,c-1],rtol=0,atol=1e-8)
                arr[:,c-1]=score(a,b,m,W)
                if key!='linked':np.testing.assert_allclose(arr[0,c-1],ref[key+'100'][0,c-1],rtol=0,atol=1e-8)
            res[key]=arr
    else:
        z=dict(np.load(f'area/{tag}.npz'))
        for k in 'SML':
            arr=np.full((2001,18),np.nan)
            for c in range(1,19):
                x=score(z[k+str(c)],gt[k][c-1],full,weights['full'],c in ids[k]);arr[:len(x),c-1]=x
            np.testing.assert_allclose(arr[0],z[k],rtol=0,atol=1e-8);res[k]=arr
    np.savez_compressed(dest,**res);print(tag,'OK',time.ctime(),flush=True)
print('DONE',flush=True)
