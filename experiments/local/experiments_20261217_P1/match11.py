from match import *
from amend11 import verified

def make_weights():
    rows=list(csv.DictReader(open('groups11.csv')));n=len(rows);g=np.array([int(r['group']) for r in rows]);keep=np.array([bool(int(r['screened'])) for r in rows]);assert n==11738 and g.max()+1==11725 and keep.sum()==11687
    assert [r['stem'] for r in rows]==(S/'meta/test.txt').read_text().split();W=np.zeros((2*nboot+3,n),np.uint8);W[0]=1;W[nboot+1]=[x['height']==x['width']==800 for x in read(S/'ditest.json')['images']];W[nboot+2]=keep;assert W[nboot+1].sum()==n-19
    for count,ix,offset in [(11725,slice(None),1),(11687,keep,nboot+3)]:
        rng=np.random.Generator(np.random.PCG64(B['test_seed']))
        for i in range(nboot):
            w=np.bincount(rng.integers(count,size=count),minlength=count);assert w.max()<256;W[offset+i,ix]=w[g] if offset==1 else w
    assert (W[nboot+2:].sum(1)==11687).all() and not W[nboot+2:,~keep].any()
    for i,row in enumerate(rows):
        if row['relation'].startswith('inside'):assert np.array_equal(W[:nboot+1,i],W[:nboot+1,g.tolist().index(g[i])])
    return W

def run():
    verified()
    for p in ('dev/lock.json','test/input.json','test/exports.json'):
        for f,h in check(p)['files'].items():assert sha(f)==h,f
    W=make_weights();dest=P('test/draws.npy')
    if dest.exists():assert np.array_equal(np.load(dest),W)
    else:np.save(dest,W)
    for k in keys:
        for u in scales:score('test',k,u,W)
if __name__=='__main__':run()
