from open_choose import *

def describe(z):
 assert z.shape==(4003,) and np.isfinite(z).all()
 return dict(full=float(z[0]),ci=np.quantile(z[1:2001],[.025,.975]).tolist(),standard=float(z[2001]),screened=float(z[2002]),screened_ci=np.quantile(z[2003:],[.025,.975]).tolist())
def delta(A,w,b,ix):
 assert ix.any();weights=(Q[ix].T@(np.eye(4)[w[ix]]-np.eye(4)[b[ix]]))/ix.sum();z=np.einsum('bcm,cm->b',A,weights)
 t=Q@A[0];d=(t[j,w]-t[j,b])[ix];assert abs(z[0]-d.mean())<1e-9
 return dict(n=len(d),win=int((d>1e-10).sum()),lose=int((d< -1e-10).sum()),**describe(z))
def evaluate(u):
 lock=read('dev/openrsd.lock.json');assert sha('dev/openrsd.lock.json')==P('dev/openrsd.lock.sha256').read_text().strip() and lock['plan']==sha('OPEN_PLAN.md') and lock['decision']==sha('open_choose.py') and lock['openrsd']==sha('openrsd.py') and lock['score']==sha('open_score.py')
 d=lock['scales'][str(u)];devap=load('dev',u)[0];w=np.array(d['choices']);assert np.array_equal(win(Q@devap),w)
 g=np.full(len(j),lock['global']);prev=win((Q@devap)[:,:3]);all5=j<N;openrsd=(w==3)&all5
 T=load('test',u);task=Q@T[0];oracle=win(task)
 results=dict(at=now(),lock=sha('dev/openrsd.lock.json'),analysis=sha(__file__),u=u,names=names,mean=T[0].mean(0).tolist(),test_winners=count(oracle),dev_winners=count(w),openrsd_retained=int((openrsd&(oracle==3)).sum()),openrsd_vs_global=delta(T,w,g,openrsd) if openrsd.any() else None,task_vs_global=delta(T,w,g,all5),task_vs_original_policy=delta(T,w,prev,all5),original_vs_global=delta(T,prev,np.zeros_like(g),all5),oracle_minus_global=float((task.max(1)-task[j,g])[:N].mean()),applications={t[0]:dict(dev=names[w[i]],test_best=names[oracle[i]],test_ap=task[i].tolist(),delta=float(task[i,w[i]]-task[i,g[i]])) for i,t in enumerate(D['tasks'],N)})
 if u==400:assert abs(results['original_vs_global']['full']+.397278)<1e-6
 print(u,results['mean'],results['task_vs_global'],results['openrsd_vs_global'],flush=True)
 dest=P(f'test/open_analysis{u}.json');store(dest,results)
if __name__=='__main__':
 for arg in sys.argv[1:]:evaluate(int(arg))
