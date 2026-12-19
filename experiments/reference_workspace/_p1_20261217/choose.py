from core import *
import itertools
B=D['bootstrap'];eps=D['tie_epsilon_ap'];N=15504
q=list(itertools.combinations(ids,5))+[tuple(t[2]) for t in D['tasks']];assert len(q)==N+8
names=['-'.join(map(str,r)) for r in q[:N]]+[t[0] for t in D['tasks']];Q=np.array([[int(i in r)/len(r) for i in ids] for r in q]);J=np.arange(len(Q));rules=['Global','Scale-aware','Category-aware','Mean-shift','Task-aware','Uncertainty-aware']
def winner(x):return (x>=x.max(axis=-1,keepdims=True)-eps).argmax(axis=-1)
def load(split,u,aux=False):
    out=[]
    for k in keys:
        p=P(split)/(k+str(u)+('.official' if aux else '')+'.score.json');info=read(p);assert info['npz']==sha(p.with_suffix('.npz')) and info['pred']==sha(raw(split,k,u));out.append(np.load(p.with_suffix('.npz'))['ap'])
    return np.stack(out,axis=-1)
def choose(n,X,Y):
    a=X[0,:,:n];b=Y[0,:,:n];assert np.isfinite([a,b]).all();all0=a.mean(0);allt=b.mean(0);cat=Q@a;task=Q@b;g=int(winner(all0));w=winner(task);s=int(winner(allt));pol=np.stack([np.full(len(Q),g),np.full(len(Q),s),winner(cat),winner(cat+allt-all0),w,np.full(len(Q),g)],1);lo=np.full(len(Q),np.nan);valid=np.zeros(len(Q),int);stability=np.zeros(len(Q));validg=np.isfinite(X[1:,:,:n]).all((1,2));stableg=float((winner(X[1:,:,:n][validg].mean(1))==g).mean());dist=Y[1:,:,:n]
    for i in range(0,len(J),512):
        j=J[i:i+512];a=np.nan_to_num(dist).transpose(0,2,1)@Q[j].T;a=a.transpose(0,2,1);good=(~np.isfinite(dist).all(axis=2));keep=(good.astype(float)@Q[j].T)==0;valid[j]=keep.sum(0);stability[j]=((winner(a)==w[j])&keep).sum(0)/np.maximum(1,valid[j]);z=a[:,np.arange(len(j)),w[j]]-a[:,:,g];z[~keep]=np.nan;lo[j]=np.nanquantile(z,0.05/(n*(n-1)),axis=0,method='linear')
    switch=(lo>0)&(valid>=B['min_valid'])&(w!=g);pol[switch,-1]=w[switch];return pol,valid,lo,stability,stableg

def run():
    assert not P('dev/lock.json').exists();check('dev/input.json');summary={};X=load('dev',800);files=['core.py','world.py','match.py','choose.py','ap.cpp','ap.so','design.json','seal.json','dev/input.json','dev/images.json','dev/draws.npy','logs/dev1','logs/match','dior_ap.csv','dior_registry.csv']
    with open('dev/decisions.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['pool','content','task',*rules,'valid_draws','lower_task_minus_default','task_reselection_fraction'])
        for u in scales:
            Y=load('dev',u);Z=load('dev',u,True);print('AP',u,Y[0].mean(0),flush=True);files.extend([str(raw('dev','yolo',u)),f'dev/yolo{u}.ok',f'dev/official{u}.json'])
            for k in keys:
                files.extend(str(p) for p in P('dev').glob(k+str(u)+'*.score.*'))
            for n in (3,2):
                pol,v,l,st,sg=choose(n,X,Y);w=pol[:,4];pt=Q@Y[0,:,:n];official=winner(Q@Z[0,:,:n]);g=pol[0,0];count=lambda x:np.bincount(x[:N],minlength=n).tolist();out=dict(devAP=Y[0,:,:n].mean(0).tolist(),officialAP=Z[0,:,:n].mean(0).tolist(),changed_official=int((official[:N]!=w[:N]).sum()),counts={r:count(p) for r,p in zip(rules,pol.T)},task_switches=int((w[:N]!=g).sum()),same_dev=float((pt[J,w]-pt[:,g])[:N].mean()),global_stability=sg,task_stability_mean=float(st[:N].mean()),min_valid=int(v.min()),applications={t:[models[a] for a in p] for t,p in zip(names[N:],pol[N:])});summary[f'{n}_{u}']=out
                for t,p,m,b,h in zip(names,pol,v,l,st):wr.writerow([n,u,t,*[models[a] for a in p],m,b if m>=B['min_valid'] else '',h])
                print(n,u,out['counts'],out['same_dev'],out['changed_official'],out['min_valid'],flush=True)
    assert abs(summary['2_400']['same_dev']-0.2722294233445784)<1e-9
    save('dev/summary.json',summary);files+=['dev/decisions.csv','dev/summary.json'];seal('dev/lock.json',dict(files={p:sha(p) for p in files},rows=len(q)*6,order=models,bootstrap=B,draw_method='PCG64 integers with replacement, manifest order; bincount; fixed score ties',test_ap_seen=False))
if __name__=='__main__':run()
