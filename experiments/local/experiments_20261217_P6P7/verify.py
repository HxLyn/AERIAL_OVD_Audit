"""Independent bitset enumeration and linkage to P1/P1B and P8 sealed results."""
from analyze import ROOT, P8, np, read, sha, same, csv, json, sys, dump, load, MODELS, draws, interval

def table(path):
    with path.open() as f: return list(csv.DictReader(f))

def replay(vis):
    names,D,T,r=load(vis);n=len(names);report={};screen={};aux=[]
    p1=ROOT.parent/'experiments_20261217_P1/results';pb=ROOT.parent/'experiments_20261217_P1B/results'
    if not vis:
        for s,data in [('dev',D),('test',T)]:
            for u in data:
                raw=[]
                for i,k in enumerate(['lft','zs','yolo','itc']):
                    file=(p1 if i<3 else pb)/s/f'{k}{u}.score.npz'
                    assert sha(file)==read(file.with_suffix('.json'))['npz']
                    raw.append(np.load(file)['ap'])
                x=np.stack(raw,axis=2);same(data[u],x[0] if s=='dev' else x[:2001]);
                if s=='test':assert x.shape==(4003,n,4);screen[u]=x[2002:]
        report['raw_ap_files']=24
    rows=table(r/'sizes.csv');deltas=table(r/'differences.csv');size=2**n
    # Reconstruct all inventories via bit masks, independent of itertools ordering.
    q=((np.arange(1,size,dtype=np.uint32)[:,None]>>np.arange(n,dtype=np.uint32))&1).astype(np.uint8)
    K=q.sum(1).astype(int);z=np.arange(1,n+1);tot=np.bincount(K)[1:];j=np.arange(size-1);count=0
    for u in D:
        d=q@D[u]/K[:,None];t=q@T[u][0]/K[:,None]
        for m in (3,4):
            eps=1.e-10;g=next(i for i,a in enumerate(D[800][:,:m].mean(0)) if a>=D[800][:,:m].mean(0).max()-eps)
            w=np.full(len(q),-1);mx=d[:,:m].max(1)
            for i in reversed(range(m)):w[d[:,i]>=mx-eps]=i
            assert min(w)>=0;B=t[j,w]-t[:,g];O=t[:,:m].max(1)-t[:,g];R=t[:,:m].max(1)-t[j,w]
            sub=[x for x in rows if int(x['pool'])==m and int(x['scale'])==u];assert len(sub)==n
            for field,v in [('switch',w!=g),('harm',B<-eps),('benefit',B>eps),('B',B),('O',O),('R',R),('dev',d[j,w]-d[:,g])]:
                s=np.bincount(K,weights=v)[1:];s=s/tot if v.dtype!=bool else s
                same(s,[float(x[field]) for x in sub]);count+=n
            a=sub[4];f=K==5
            if not vis:
                ref=read(pb/'test'/f'analysis{u}.json');p=ref['original_vs_global' if m==3 else 'task_vs_global']
                same([float(a[k]) for k in ('B','B_lo','B_hi','harm','benefit')],[p['full'],*p['ci'],p['lose'],p['win']])
                if m==3:
                    old=read(p1/'test/analysis.json')['pools'][f'3_{u}']['rules']['Task-aware'];same(float(a['R']),old['regret'])
                else:
                    same(float(a['O']),ref['oracle_minus_global']);b=next(x for x in deltas if int(x['scale'])==u);p2=ref['task_vs_original_policy'];same([float(b[k]) for k in ('B','B_lo','B_hi')],[p2['full'],*p2['ci']])
                v=screen[u][:,:,:m];A=q[f]/5;sel=w[f];keep=~q[f][:,[names.index(k) for k in ('golffield','windmill','airport')]].any(1)
                for label,ix in [('all',np.ones(len(A),bool)),('exclude_three',keep)]:
                    x=A[ix];y=sel[ix];diff=x@(v[0]-v[0,:,g,None]);b=diff[np.arange(len(y)),y]
                    weights=x.T@(np.eye(m)[y]-np.eye(m)[g])/len(x);boot=(v*weights).sum((1,2));same(boot[0],b.mean());l,h=interval(boot)
                    if label=='all':same([boot[0],l,h],[p['screened'],*p['screened_ci']])
                    aux.append(dict(pool=m,scale=u,subset=label,n=len(x),switch=(y!=g).sum(),harm=(b<-eps).sum(),B=b.mean(),B_lo=l,B_hi=h,O=diff.max(1).mean(),R=diff.max(1).mean()-b.mean()))
            else:
                # Independent direct evaluation of all draws for the five-class estimand.
                valid=np.isfinite(T[u]).all((1,2));t0=T[u][valid,:,:m];ids=np.nonzero(q[f])[1].reshape(-1,5);sel=w[f]
                by_task=t0[:,ids,:].mean(2);vals=by_task[:,np.arange(len(sel)),sel];o=by_task.max(2);base=by_task[:,:,g]
                z0=np.load(r/'draws.npz');assert np.array_equal(valid,z0['valid']);
                for field,v in [('B',vals-base),('O',o-base),('R',o-vals)]:same(v.mean(1),z0[f'{m}_{u}_{field}'])
    if aux:dump(r/'screened.csv',aux)
    report.update(inventories_per_condition=size-1,verified_summary_cells=count,terms=['switch','harm','benefit','B','O','R','dev'],passed=True)
    (r/'verification.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':replay(sys.argv[1]=='P8')
