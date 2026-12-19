"""Descriptive decomposition only, chosen after inspecting P1B Test."""
from pathlib import Path as P
import numpy as np,json,itertools,csv
R=P('results');B=P('../experiments_20261217_P1/results');names=['lft','zs','yolo','openrsd'];d=json.loads((R/'dev/openrsd.lock.json').read_bytes());tasks=json.loads(P('../experiments_20261215_R9_DIOR/design.json').read_bytes())['tasks'];ix=np.array(list(itertools.combinations(range(20),5)));N=len(ix);r=np.arange(N);out={}
def load(s,u):return np.stack([np.load((R if k=='openrsd' else B)/s/f'{k}{u}.score.npz')['ap'] for k in names],axis=2)
def desc(z):return [float(z[0]),*np.quantile(z[1:2001],[.025,.975]).tolist()]
for u in (800,560,400):
 if not (R/f'test/openrsd{u}.score.npz').exists():continue
 A=load('test',u);old=load('dev',u)[0][ix].mean(1)[:,:3].argmax(1);scores=A[0][ix].mean(1);best=scores.argmax(1);w=np.array(d['scales'][str(u)]['choices'][:N]);z={}
 for k,name in enumerate(names[1:],1):
  sel=w==k
  if not sel.any():continue
  v=(A[:,:,k]-A[:,:,0])@np.bincount(ix[sel].ravel(),minlength=20)/(sel.sum()*5);adv=(scores[:,k]-scores[:,0])[sel];assert abs(adv.mean()-v[0])<1e-9
  z[name]=dict(n=int(sel.sum()),wins_vs_lft=int((adv>1e-10).sum()),wins_all=int((best[sel]==k).sum()),conditional=desc(v),overall_contribution=desc(v*sel.mean()))
 z['openrsd_from_original']=dict(zip(names[:3],np.bincount(old[w==3],minlength=3).tolist()));z['OpenRSD_minus_Lft']=desc((A[:,:,3]-A[:,:,0]).mean(1));z['OpenRSD_minus_Lft_T2']=desc((A[:,[7,3],3]-A[:,[7,3],0]).mean(1));z['OpenRSD_minus_Lft_T7']=desc((A[:,[0,1,3,7,15],3]-A[:,[0,1,3,7,15],0]).mean(1))
 z['OpenRSD_test_wins']=int((best==3).sum());z['OpenRSD_only_Lft_comparison_wins']=int((scores[:,3]>scores[:,0]+1e-10).sum());z['missed_OpenRSD_wins']=int(((w!=3)&(best==3)).sum());out[u]=z
 print(u,z)
if 400 in out and 560 in out:
 A=load('test',400);C=load('test',560);delta=A[:,:,3]-A[:,:,0]-C[:,:,3]+C[:,:,0];out['paired_400_minus_560']=dict(overall=desc(delta.mean(1)),T2=desc(delta[:,[7,3]].mean(1)));print(out['paired_400_minus_560'])
if 800 in out and 400 in out:
 A=load('test',400);C=load('test',800);delta=A[:,:,3]-A[:,:,0]-C[:,:,3]+C[:,:,0];out['paired_400_minus_800']=dict(overall=desc(delta.mean(1)),T2=desc(delta[:,[7,3]].mean(1)));print(out['paired_400_minus_800'])
(R/'open_breakdown.json').write_text(json.dumps(out,indent=2))
