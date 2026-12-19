# Cross-check the vectorized conservative gate with the uncompressed P1 kernel and direct quantiles.
from study import *
a=np.load('evidence/choices.npz');p=a['policy'];count=0
for rep,n in [(0,50),(1,100),(2,200),(3,400)]:
    sel=np.sort(perms[rep,:n]);rng=np.random.default_rng([B['dev_seed'],rep,n]);W=np.zeros((2001,586),np.uint8);W[0,sel]=1
    for b in range(1,2001):W[b]=np.bincount(sel[rng.integers(n,size=n)],minlength=586)
    assert (W.sum(1)==n).all()
    res=np.empty((3,20,2001))
    for k,model in enumerate(Y):
        for c in range(20):
            row=np.ascontiguousarray(model[str(c+1)]);cnt=np.ascontiguousarray(ng[c]);assert row.dtype==np.uint16 and cnt.dtype==np.int32
            fn(row.shape[1],2001,586,*[a.ctypes.data for a in (row,cnt,W,rec,res[k,c])])
    y=res.transpose(2,1,0);i=rep*4+[50,100,200,400].index(n)+1
    np.testing.assert_allclose(y[0],a['ap400'][i],rtol=0,atol=1e-10,equal_nan=True)
    w=p[i,0];r=np.zeros_like(w);js=np.where(w>0)[0]
    for l in range(0,len(js),128):
        j=js[l:l+128];x=y[1:,T[j],:].mean(2);h=x[:,np.arange(len(j)),w[j]]-x[:,:,0];valid=np.isfinite(h).sum(0);good=np.flatnonzero(valid>=1900)
        if len(good):
            q=np.nanquantile(h[:,good],.05/6,axis=0,method='linear');z=j[good[q>0]];r[z]=w[z]
    np.testing.assert_array_equal(r,p[i,1]);count+=len(js);print(rep,n,len(js),int((r>0).sum()))
print('PASS',count)
