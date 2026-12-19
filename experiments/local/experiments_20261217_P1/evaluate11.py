from choose import *
from prepare import L

def policies():
    acc={(n,u):[] for n in (2,3) for u in scales}
    for r in csv.DictReader(open('dev/decisions.csv')):
        t=acc[int(r['pool']),int(r['content'])];assert r['task']==names[len(t)];t.append([models.index(r[v]) for v in rules])
    assert all(len(v)==len(q) for v in acc.values());return {k:np.array(v) for k,v in acc.items()}
def ratio(a,b):return float(a/b) if b else None
def summary(a):
    v=a[np.isfinite(a)];return [len(v),*(np.quantile(v,[.025,.975],method='linear').tolist() if len(v)>=B['min_valid'] else [None,None])]
def rq(x):
    d=x[:,0]-x[:,1];g=float(d.mean());dif=Q[:N]@d;w=int(np.sign(g)) if abs(g)>eps else 0;lo=np.cumsum(np.sort(w*d))/np.arange(1,21);return dict(delta_ft_zs=g,k_star=int(np.flatnonzero(lo>eps)[0])+1 if w else None,winner='L-ft' if w>0 else 'ZS' if w<0 else 'tie',reversed=int((dif*w < -eps).sum()) if w else None,ties=int((abs(dif)<=eps).sum()))
def compare(p,x,n,u):
    assert x.shape==(B['draws']+2,20,n) and p.max()<n;z=Q@x[0];alt=Q@x[-1];g=p[:,0];assert len(set(g))==1;globalAP=z[J,g];oracle=z.max(1);result={};vv=x[1:-1];mask=np.isfinite(vv).all((1,2));app=[]
    for t,r in enumerate(rules):
        w=p[:,t];sel=z[J,w];gain=sel-globalAP;regret=oracle-sel;sw=w!=g;harm=sw&(gain< -eps);assert np.all(gain[~sw]==0);a=sw[:N].sum();h=harm[:N].sum()
        # With a frozen decision in each row the mean gain is a linear contrast of class APs.
        coeff=Q[:N].T@(np.eye(n)[w[:N]]-np.eye(n)[g[:N]])/N;np.testing.assert_allclose((coeff*x[0]).sum(),gain[:N].mean(),atol=1e-11,rtol=0)
        boot=np.einsum('bij,ij->b',vv[mask],coeff);v,l,b=summary(boot);mean=float(gain[:N].mean());assert np.isclose(mean,float(np.mean(sel[:N])-globalAP[:N].mean()))
        if v:
            testrow=Q[:N]@vv[mask][0];assert abs(boot[0]-(testrow[J[:N],w[:N]]-testrow[J[:N],g[:N]]).mean())<1e-10
        result[r]=dict(gain=mean,ci95=[l,b],valid=v,standard_only_gain=float((coeff*x[-1]).sum()),regret=float(regret[:N].mean()),error=float((regret[:N]>eps).mean()),switches=int(a),switch_rate=ratio(a,N),harmful=int(h),harm_all=ratio(h,N),harm_switched=ratio(h,a),more_than_one=float((gain[:N]>1).mean()),loss_over_one=float((gain[:N]<-1).mean()),selected=np.bincount(w[:N],minlength=n).tolist())
        for j in J[N:]:
            qj=Q[j]>0;s=vv[:,qj,w[j]].mean(1)-vv[:,qj,g[j]].mean(1);v,l,b=summary(s);app.append([n,u,names[j],r,models[g[j]],models[w[j]],globalAP[j],sel[j],gain[j],regret[j],oracle[j],v,l,b])
    return dict(rules=result,oracle_wins_tiebroken=np.bincount(winner(z[:N]),minlength=n).tolist(),oracle_ties=int((((oracle[:,None]-z)<=eps).sum(1)[:N]>1).sum()),oracle_gain=float((oracle-globalAP)[:N].mean())),app

def reversals(xs):
    a,b=[Q[:N]@(xs[u][0,:,0]-xs[u][0,:,1]) for u in (800,400)];return set(np.flatnonzero(((a>eps)&(b< -eps))|((a< -eps)&(b>eps))).tolist())
def run():
    assert sha('dev/lock.json')==L;assert sha('dev/decisions.csv')==check('dev/lock.json')['files']['dev/decisions.csv'];check('test/exports.json');assert check('test/input.json')['files']['evaluate.py']==sha('evaluate.py')
    p=policies();dev={u:load('dev',u) for u in scales};raw_test={u:load('test',u) for u in scales};test={u:x[:B['draws']+2] for u,x in raw_test.items()};a,b=reversals(dev),reversals(test);c=len(a&b);out=dict(reversals=dict(dev=len(a),test=len(b),both=c,precision=ratio(c,len(a)),recall=ratio(c,len(b)),iou=ratio(c,len(a|b))),rq1={},test_ap={},pools={})
    for label,X in [('dev',dev),('test',test)]:
        d={str(u):rq(x[0]) for u,x in X.items()};d['shift']=d['400']['delta_ft_zs']-d['800']['delta_ft_zs'];d['changed']=d['400']['winner']!=d['800']['winner'];out['rq1'][label]=d
    with open('test/tasks.csv','w',newline='') as fh,open('test/gains.csv','w',newline='') as gh:
        w=csv.writer(fh);w.writerow(['pool','content','task','rule','global','chosen','globalAP','chosenAP','gain','regret','oracle','valid','lower','upper']);gw=csv.writer(gh);gw.writerow(['pool','content','task','globalAP','oracleAP',*[f'{r}_{s}' for r in rules for s in ['gain','regret']]])
        for u,x in test.items():
            out['test_ap'][str(u)]=x[0].mean(0).tolist()
            for n in (2,3):
                pol=p[n,u];r,app=compare(pol,x[:,:,:n],n,u);w.writerows(app);out['pools'][f'{n}_{u}']=r;z=Q@x[0,:,:n];oracle=z.max(1);s=z[J[:,None],pol];diff=np.stack([s-s[:,:1],oracle[:,None]-s],axis=2).reshape(len(q),-1)
                for i in range(N):gw.writerow([n,u,names[i],s[i,0],oracle[i],*diff[i]])
    out['screened']={}
    with open('test/screened_tasks.csv','w',newline='') as fh:
        w=csv.writer(fh);w.writerow(['pool','content','task','rule','global','chosen','globalAP','chosenAP','gain','regret','oracle','valid','lower','upper'])
        for u,x in raw_test.items():
            sub=x[B['draws']+2:];assert len(sub)==B['draws']+1
            for n in (2,3):
                s,app=compare(p[n,u],np.concatenate([sub[:,:,:n],sub[:1,:,:n]]),n,u);w.writerows(app)
                for v in s['rules'].values():del v['standard_only_gain']
                s['ap']=sub[0,:,:n].mean(0).tolist();out['screened'][f'{n}_{u}']=s
            for section in ['pools','screened']:
                assert abs(out[section][f'2_{u}']['rules']['Task-aware']['gain']-out[section][f'3_{u}']['rules']['Task-aware']['gain'])<1e-10
    out['screened_sensitivity']=out['screened']['3_400']['rules']['Task-aware']
    out['primary']=out['pools']['3_400']['rules']['Task-aware'];print(stamp(),out['primary'],flush=True);save('test/analysis.json',out);files=[*P('test').glob('*.score.*'),*[P('test')/s for s in ('analysis.json','gains.csv','tasks.csv','screened_tasks.csv','draws.npy','exports.json','input.json')],P('dev/lock.json'),P('evaluate.py'),P('evaluate11.py'),P('amend11.json'),P('groups11.csv')];seal('test/final.json',dict(files={str(f):sha(f) for f in files},primary=out['primary']))
if __name__=='__main__':run()
