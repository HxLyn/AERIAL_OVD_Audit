from pathlib import Path
import csv, hashlib, itertools, json, ctypes as ct, multiprocessing as mp, time, sys
import numpy as np
P=Path('../_p1_20261217')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
keys=['lft','zs','yolo'];rules=['Task-aware','Uncertainty-aware']
locks={'dev/lock.json':'1403ddd211eb63fcc072f355d3c37f803d1c13116c80cd49f3405d37d5588b9c','test/final.json':'6787f1ffd1e0816562e859e62bfad253fbc15e3a432717b267bf35322ccef48f'}
for f,h in locks.items():assert sha(P/f)==h
files={k:v for f in locks for k,v in read(P/f)['files'].items()}
def checked(k):
    assert sha(P/k)==files[k],k
    return P/k
D=read(checked('design.json'));models=D['models_tie_order'];eps=D['tie_epsilon_ap'];B=D['bootstrap']
assert models==['L-ft','ZS','YOLOv8s-Worldv2'] and B['draws']==2000 and B['min_valid']==1900 and eps==1e-10
T=np.array(list(itertools.combinations(range(20),5)));N=len(T);idx=np.arange(N)
Q=np.zeros((N,20));Q[idx[:,None],T]=.2
fn=ct.CDLL(str(checked('ap.so'))).sample;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
rec=np.linspace(0,1,101)
def readdev(k,u):
    with np.load(checked(f'dev/{k}{u}.score.npz')) as f:return {i:f[i] for i in f.files}
Y=[readdev(k,400) for k in keys];X=[readdev(k,800) for k in keys]
ng=Y[0]['ngt'];assert ng.shape==(20,586) and ng.sum()==3379 and all(np.array_equal(f['ngt'],ng) for f in X+Y)
refW=np.load(checked('dev/draws.npy'));assert refW.shape==(2001,586)
test=np.column_stack([np.load(checked(f'test/{k}400.score.npz'))['ap'][0] for k in keys]);assert np.isfinite(test).all()
score=Q@test;gain=score-score[:,0,None]
perms=np.array([r.permutation(586) for r in [np.random.default_rng(2026121705)] for _ in range(500)],dtype=np.uint16)
def calculate(data,ids,W):
    n=len(ids);m=len(W);pos=np.full(586,-1,int);pos[ids]=np.arange(n)
    assert W.flags.c_contiguous and W.dtype==np.uint8 and W.shape==(m,n) and (W.sum(1)==n).all()
    out=np.empty((3,20,m));cnt=np.ascontiguousarray(ng[:,ids],dtype=np.int32)
    for a,f in enumerate(data):
        for c in range(20):
            src=f[str(c+1)];ix=pos[src[0]];keep=ix>=0
            row=np.ascontiguousarray([ix[keep],src[1,keep]],dtype=np.uint16)
            fn(row.shape[1],m,n,*[x.ctypes.data for x in [row,cnt[c],W,rec,out[a,c]]])
    return out.transpose(2,1,0)
def winner(x):return (x>=x.max(-1,keepdims=True)-eps).argmax(-1)
def decisions(y):
    # Missing classes never enter a decision. Represent incomplete bootstrap draws by +inf only for order statistics.
    good=np.isfinite(y).all(2);support=good[0,T].all(1);w=np.zeros(N,np.uint8)
    w[support]=winner(y[0,T[support]].mean(1))
    safe=np.zeros_like(w);valid=np.zeros(N,np.uint16);lo=np.full(N,np.nan)
    bad=(~good[1:]).T.copy();null=np.packbits(bad,axis=1);bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(1,dtype=np.uint16)
    # Count common valid draws via union of missing-label bitmaps.
    j=np.flatnonzero(support)
    valid[j]=2000-bits[np.bitwise_or.reduce(null[T[j]],axis=1)].sum(1)
    j=np.flatnonzero((w!=0)&(valid>=1900));diff=(y[1:]-y[1:,:,:1]).transpose(2,1,0).copy()
    for l in range(0,len(j),256):
        a=j[l:l+256];x=diff[w[a,None],T[a]].mean(1);v=valid[a].astype(int)
        assert np.array_equal(np.isfinite(x).sum(1),v)
        x[~np.isfinite(x)]=np.inf;z=(v-1)*(.05/6);k=z.astype(int);r=np.arange(len(a));x.partition([15,16,17],axis=1)
        lo[a]=x[r,k]+(z-k)*(x[r,k+1]-x[r,k]);b=a[lo[a]>0];safe[b]=w[b]
    return np.array([w,safe]),support,valid,lo

def reference(file):
    rows=[r for r in csv.DictReader(open(checked(file))) if r['pool']=='3' and r['content']=='400'][:N]
    assert [r['task'] for r in rows]==['-'.join(map(str,t+1)) for t in T];return rows

def run(job):
    rep,n=job;ids=np.arange(586) if n==586 else np.sort(perms[rep,:n]);m=ng[:,ids].sum(1)
    if n==586:W=refW
    else:
        rng=np.random.default_rng([B['dev_seed'],rep,n]);W=np.ones((2001,n),np.uint8)
        draw=rng.integers(n,size=(2000,n));a=np.bincount((draw+n*np.arange(2000)[:,None]).ravel(),minlength=2000*n);assert a.max()<256;W[1:]=a.reshape(-1,n)
    y=calculate(Y,ids,W);assert np.array_equal(np.isfinite(y[0]).all(1),m>0)
    g=int(winner(calculate(X,ids,W[:1])[0].mean(0))) if (m>0).all() else -1
    pol,ok,v,lo=decisions(y);assert (pol[:,~ok]==0).all()
    if n==586:
        np.testing.assert_allclose(y,np.stack([x['ap'] for x in Y],axis=-1),atol=1e-10,rtol=0)
        d=reference('dev/decisions.csv');t=reference('test/gains.csv');assert g==0 and all(r['Global']==models[0] for r in d)
        assert np.array_equal(v,[int(r['valid_draws']) for r in d]);q=np.isfinite(lo)
        err=np.abs(lo[q]-np.array([float(r['lower_task_minus_default']) for r in d])[q]).max();assert err<1e-10
        for w,rule in zip(pol,rules):
            assert np.array_equal(w,[models.index(r[rule]) for r in d]);np.testing.assert_allclose(gain[idx,w],[float(r[rule+'_gain']) for r in t],rtol=0,atol=1e-10)
        assert (pol!=0).sum(1).tolist()==[3479,58];print('Anchor pass, max lower error',err,flush=True)
    rows=[]
    for w,rule in zip(pol,rules):
        b=gain[idx,w];sw=w!=0
        rows.append(dict(rep=rep,n=n,rule=rule,classes=int((m>0).sum()),global800=g,covered=int(ok.sum()),eligible=int((v>=1900).sum()),switch=int(sw.sum()),zs=int((w==1).sum()),world=int((w==2).sum()),harm=int((b< -eps).sum()),benefit=int((b>eps).sum()),loss1=int((b< -1).sum()),gain1=int((b>1).sum()),mean_gain=float(b.mean()),supported_gain=float(b[ok].mean()) if ok.any() else None))
    return rows,pol,m,y[0]

if __name__=='__main__':
    start=time.monotonic();anchor=run((-1,586));print(anchor[0],flush=True)
    if 'pilot' in sys.argv:
        for n in (50,100,200,400):
            s=time.monotonic();run((0,n));print('pilot',n,time.monotonic()-s)
        sys.exit()
    out=Path('evidence');out.mkdir();np.save(out/'permutations.npy',perms);np.save(out/'test_ap.npy',test)
    jobs=[(i,n) for i in range(500) for n in (50,100,200,400)]
    with mp.get_context('fork').Pool(12) as pool,open(out/'rows.csv','x',newline='') as fh:
        wr=csv.DictWriter(fh,fieldnames=list(anchor[0][0]));wr.writeheader();allpol=[];counts=[];points=[]
        for i,(rows,p,m,a) in enumerate(itertools.chain([anchor],pool.imap(run,jobs))):
            wr.writerows(rows);allpol.append(p);counts.append(m);points.append(a)
            if i%100==0:fh.flush();print(i,round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(out/'choices.npz',policy=np.array(allpol),support=np.array(counts),ap400=np.array(points),tasks=T)
    for f,h in locks.items():assert sha(P/f)==h
    with open('finished.json','x') as fh:json.dump(dict(p1=locks,numpy=np.__version__,python=sys.version,files={str(f):sha(f) for f in [*out.iterdir(),Path('study.py'),Path('DESIGN.md'),Path('run.sh')]}),fh,indent=1)
    print('COMPLETE',flush=True)
