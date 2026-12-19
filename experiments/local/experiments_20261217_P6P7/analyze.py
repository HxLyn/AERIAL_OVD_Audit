"""DIOR P6/P7 and VisDrone P8. All AP values in percentage points."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[name]='1'
from pathlib import Path
import sys, hashlib, csv, json, math, itertools
import numpy as np
ROOT=Path(__file__).resolve().parent
P8=ROOT.parent/'experiments_20261217_P8'
MODELS=['L-ft','ZS','YOLOv8s-Worldv2','ITC-OVAD']
EPS=1.e-10

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_bytes())
def win(x): return (x>=x.max(-1,keepdims=True)-EPS).argmax(-1)
def same(x,y): np.testing.assert_allclose(x,y,atol=2e-9,rtol=0)
def dump(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ratio(a,b): return a/b if b else None

def load(vis):
    if not vis:
        p=ROOT/'paired.npz';assert sha(p)=='748f641722b7f3ac8835e62152644958e6a9daea001a808b31cff167630ca327'
        x=np.load(p);d={u:x['dev'+str(u)][0] for u in [400,560,800]};t={u:x['test'+str(u)] for u in d}
        return list(x['words']),d,t,ROOT/'results'
    r=P8/'archive';assert sha(r/'lock.json')==read(r/'complete.json')['lock']==(r/'lock.sha256').read_text().strip()
    for s,lock in [('val','lock'),('test','complete')]:
        assert sha(r/(s+'_ap.npz'))==read(r/(lock+'.json'))['files'][s+'_ap.npz']
    x=np.load(r/'val_ap.npz');y=np.load(r/'test_ap.npz');assert np.array_equal(x['words'],y['words'])
    return list(x['words']),{u:x[str(u)][0] for u in [400,800]},{u:y[str(u)] for u in [400,800]},P8/'results'

def locked(vis):
    if vis:
        a=read(P8/'archive/lock.json');assert a['models']==['lft','zs','yolo','itc']
        return {tuple(map(int,k.split('_'))):(v['default'],v['choices']) for k,v in a['decisions'].items()}
    p=ROOT.parent/'experiments_20261217_P1/results/dev';b=ROOT.parent/'experiments_20261217_P1B/results/dev'
    assert sha(p/'lock.json')=='1403ddd211eb63fcc072f355d3c37f803d1c13116c80cd49f3405d37d5588b9c'
    assert sha(p/'decisions.csv')==read(p/'lock.json')['files']['dev/decisions.csv']
    assert sha(b/'itc.lock.json')==(b/'itc.lock.sha256').read_text().strip()
    v=read(b/'itc.lock.json');a={(4,int(k),5):(v['global'],z['choices'][:15504]) for k,z in v['scales'].items()}
    with (p/'decisions.csv').open() as f:
        for x in csv.DictReader(f):
            if x['pool']=='3' and not x['task'].startswith('T'):
                a.setdefault((3,int(x['content']),5),(MODELS.index(x['Global']),[]))[1].append(MODELS.index(x['Task-aware']))
    return a

def summarize(gain,opp,reg,sw):
    n=len(sw);neg=(gain<-EPS).sum();pos=(gain>EPS).sum();s=sw.sum()
    quant=np.quantile(gain,[.05,.25,.5,.75,.95])
    return dict(n=n,switch=s,harm=neg,benefit=pos,tie=s-pos-neg,harm_per_switch=ratio(neg,s),switch_rate=s/n,
                B=gain.mean(),O=opp.mean(),R=reg.mean(),B_per_switch=ratio(gain.sum(),s),**dict(zip(['q05','q25','q50','q75','q95'],quant)))

def interval(x):
    if len(x)<1901:return [None,None]
    return np.quantile(x[1:],[.025,.975])

def linear(q,w,g,T):
    # Re-express the fixed policy as a weighted sum of bootstrap per-class APs.
    H=np.eye(T.shape[-1]);coef=q.T@(H[w]-H[g])/len(w)
    return np.einsum('bcm,cm->b',T,coef)

def draws(q,w,g,T):
    """All fixed policies use identical draws. Re-optimize the sample oracle in each draw."""
    rows=[];j=np.arange(len(q));s=w!=g
    for start in range(0,len(T),48):
        a=q@T[start:start+48];m=a.max(-1);base=a[:,:,g];sel=a[:,j,w];diff=sel-base
        O=m-base;R=m-sel;pos=diff.clip(min=0);loss=(-diff).clip(min=0)
        miss=O*(~s);short=(m-np.maximum(base,sel))*s
        assert np.max(np.abs(R-loss-miss-short))<1.e-9
        rows.append(np.stack([v.mean(1) for v in (diff,O,R,pos,loss,miss,short)],axis=1))
    vals=dict(zip(('B','O','R','positive','harm_loss','miss_no_switch','shortfall_switched'),np.vstack(rows).T))
    same(vals['B'],vals['O']-vals['R']);same(vals['B'],vals['positive']-vals['harm_loss'])
    return vals

def estimates(base,vals):
    ans=dict(base)
    for name,x in vals.items():
        ans[name]=x[0];ans[name+'_lo'],ans[name+'_hi']=interval(x)
    return ans

def run(vis):
    words,D,T,out=load(vis);out.mkdir(exist_ok=True);n=len(words);locks=locked(vis);assert n==(10 if vis else 20)
    valid=np.logical_and.reduce([np.isfinite(a).all((1,2)) for a in T.values()]);assert valid[0] and len(valid)==2001
    for u in D:
        assert D[u].shape==(n,4) and T[u].shape==(2001,n,4) and np.isfinite(D[u]).all()
        T[u]=np.ascontiguousarray(T[u][valid]);assert T[u].min()>=0 and T[u].max()<=100
    data={k:[] for k in ('sizes','decomposition','model_choices','classes','omissions','differences','changes','model_ap')};archive={};seen=0
    for u in D:
        for m,name in enumerate(MODELS):data['model_ap'].append(dict(scale=u,model=name,dev=D[u][:,m].mean(),test=T[u][0,:,m].mean()))
    for k in range(1,n+1):
        ids=np.array(list(itertools.combinations(range(n),k)),dtype=np.int16);N=math.comb(n,k);assert len(ids)==N
        q=np.zeros((N,n));q[np.arange(N)[:,None],ids]=1/k
        same(q.sum(0)/N,np.full(n,1/n));seen+=N;j=np.arange(N)
        for u in D:
            A=q@D[u];Y=q@T[u][0];prev=None
            for m in (3,4):
                g=int(win(D[800][:,:m].mean(0)));w=win(A[:,:m]);best=win(Y[:,:m]);mx=Y[:,:m].max(1)
                if vis or k==5:
                    g0,w0=locks.pop((m,u,k));assert g==g0 and np.array_equal(w,w0)
                d=A[j,w]-A[:,g];gain=Y[j,w]-Y[:,g];opp=mx-Y[:,g];reg=mx-Y[j,w];sw=w!=g
                same(opp-reg,gain);assert np.min(d)>=-EPS*1.01
                spec=dict(scale=u,pool=m,k=k,default=MODELS[g]);stats=summarize(gain,opp,reg,sw);test=T[u][:,:,:m];B=linear(q,w,g,test);same(B[0],stats['B'])
                lo,hi=interval(B);data['sizes'].append(dict(**spec,dev=d.mean(),**stats,B_lo=lo,B_hi=hi))
                if k!=5:continue
                vals=draws(q,w,g,test);same(B,vals['B']);row=estimates(dict(**spec,dev=d.mean(),valid=len(B)-1),vals);data['decomposition'].append(row)
                for key,v in vals.items():archive[f'{m}_{u}_{key}']=v
                if prev is not None:data['differences'].append(estimates(dict(scale=u,k=k,contrast='4 minus 3'),{l:v-prev[l] for l,v in vals.items()}))
                prev=vals
                for b in range(m):
                    chosen=w==b;optimal=best==b;tp=(chosen&optimal).sum();r=chosen.sum();s=optimal.sum()
                    data['model_choices'].append(dict(**spec,model=MODELS[b],chosen=r,test_winner=s,correct=tp,precision=ratio(tp,r),recall=ratio(tp,s),contribution=gain[chosen].sum()/N,loss_count=(chosen&(gain<-EPS)).sum()))
                for i in np.where(sw)[0]:
                    data['changes'].append(dict(**spec,inventory='|'.join(words[c] for c in ids[i]),selected=MODELS[w[i]],oracle=MODELS[best[i]],dev=d[i],B=gain[i],O=opp[i],R=reg[i]))
                H=np.eye(m);coef=q.T@(H[w]-H[g])/N;oc=q.T@(H[best]-H[g])/N
                dc=(coef*D[u][:,:m]).sum(1);bc=(coef*test[0]).sum(1);oc=(oc*test[0]).sum(1)
                same([dc.sum(),bc.sum(),oc.sum()],[d.mean(),gain.mean(),opp.mean()])
                for i,name in enumerate(words):
                    data['classes'].append(dict(**spec,category=name,dev=dc[i],B=bc[i],test_minus_dev=bc[i]-dc[i],O=oc[i],R=oc[i]-bc[i]))
                omissions=[[i] for i in range(n)]
                if not vis:omissions.append([words.index(z) for z in ('golffield','windmill','airport')])
                for rm in omissions:
                    keep=~q[:,rm].any(1);assert keep.sum()==math.comb(n-len(rm),k)
                    xs=summarize(gain[keep],opp[keep],reg[keep],sw[keep]);boot=linear(q[keep],w[keep],g,test);same(boot[0],xs['B']);l,h=interval(boot)
                    data['omissions'].append(dict(**spec,excluded='|'.join(words[i] for i in rm),**xs,B_lo=l,B_hi=h))
        if k==5: print(data['decomposition'][0],flush=True)
    assert not locks and seen==2**n-1
    for name,rows in data.items():dump(out/(name+'.csv'),rows)
    np.savez_compressed(out/'draws.npz',valid=valid,**archive)
    print('Passed',out,seen,'inventories per scale and pool',valid.sum()-1,'draws')
if __name__=='__main__':
    assert sys.argv[1] in ['DIOR','P8'];run(sys.argv[1]=='P8')
