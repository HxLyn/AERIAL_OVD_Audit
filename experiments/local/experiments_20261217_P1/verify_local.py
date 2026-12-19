"""Local independent checks, no SSH and no Test data. Run from any directory."""
from pathlib import Path
import csv, hashlib, itertools, json, os
import numpy as np
os.chdir(Path(__file__).resolve().parent)
D=json.loads(Path('../experiments_20261215_R9_DIOR/design.json').read_text('utf-8'))
R=Path('results');A=R/'dev';models=D['models_tie_order'];eps=D['tie_epsilon_ap'];B=D['bootstrap']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(A/'lock.json')=='1403ddd211eb63fcc072f355d3c37f803d1c13116c80cd49f3405d37d5588b9c'
lock=json.loads((A/'lock.json').read_text());n=0
for f,h in lock['files'].items():
    p=next((r/f for r in [R,Path('.'),Path('../experiments_20261215_R9_DIOR'),Path('../R9_preview_20261215_seed1/evidence'),Path('../experiments_20261213_R5/evidence')] if (r/f).is_file()),None)
    if p is not None:assert sha(p)==h,f;n+=1
assert n>45
weights=np.load(A/'draws.npy');rng=np.random.Generator(np.random.PCG64(B['dev_seed']));assert np.array_equal(weights[0],np.ones(586))
for i in range(1,B['draws']+1):assert np.array_equal(weights[i],np.bincount(rng.integers(586,size=586),minlength=586))

def ap(row,ngt,w):
    idx,bits=row;mult=w[idx];tp=(((bits[:,None]>>np.arange(10))&1)*mult[:,None]).cumsum(0);rank=mult.cumsum();gt=int(ngt@w.astype(int));assert gt>0
    precision=np.maximum.accumulate((tp/np.maximum(1,rank[:,None]))[::-1],axis=0)[::-1];precision=np.vstack([precision,np.zeros(10)])
    return 100*np.mean([precision[np.searchsorted(tp[:,i]/gt,np.linspace(0,1,101)),i] for i in range(10)])
all_ap={};err=0;raw_err=[]
for u in D['content']:
    entries=[]
    for k in ['lft','zs','yolo']:
        f=A/f'{k}{u}.score.npz';z=dict(np.load(f));entries.append(z['ap']);s=json.loads(f.with_suffix('.json').read_text());assert s['images']==586 and s['nGT']==3379 and s['invalid']==0
        if k!='yolo':raw_err.append(s['legacy_max_err'])
        for b in (0,1,2000):
            a=[ap(z[str(c+1)],ng,weights[b]) for c,ng in enumerate(z['ngt'])];err=max(err,float(np.max(abs(a-z['ap'][b]))))
    all_ap[u]=np.stack(entries,axis=1)
assert err<1e-8 and len(raw_err)==6 and max(raw_err)<1e-8
Q={ '-'.join(map(str,r)):np.array(r)-1 for r in itertools.combinations(range(1,21),5)};Q.update({t[0]:np.array(t[2])-1 for t in D['tasks']})
policies=['Global','Scale-aware','Category-aware','Mean-shift','Task-aware','Uncertainty-aware'];tally={};crosscheck=0
with open(A/'decisions.csv') as f:
    for j,row in enumerate(csv.DictReader(f)):
        u=int(row['content']);pool=int(row['pool']);task=row['task'];key=f'{pool}_{u}';seen=tally.setdefault(key,set());assert task not in seen;seen.add(task);q=Q[task]
        x=all_ap[800][0,:pool];y=all_ap[u][0,:pool];g=x.mean(1);s=y.mean(1);c=x[:,q].mean(1);t=y[:,q].mean(1);choice=[np.flatnonzero(v>=v.max()-eps)[0] for v in [g,s,c,c+s-g,t]];lo=float(row['lower_task_minus_default']);assert int(row['valid_draws'])==2000
        if j%97==0 or task.startswith('T'):
            vals=all_ap[u][1:,:pool,:][:,:,q].mean(2);diff=vals[:,choice[4]]-vals[:,choice[0]];assert abs(np.quantile(diff,.05/(pool*(pool-1)))-lo)<1e-9;crosscheck+=1
        choice.append(choice[4] if lo>0 else choice[0]);assert [models[i] for i in choice]==[row[r] for r in policies]
assert j+1==93072==lock['rows'] and len(tally)==6 and all(set(Q)==v for v in tally.values())
out=dict(lock=sha(A/'lock.json'),local_hashes=n,legacy_rematch_max_error=max(raw_err),ap_checks=540,numpy_max_error=err,matched_draws=2000,decision_rows=j+1,lower_checks=crosscheck);print(out);(R/'independent_dev.json').write_text(json.dumps(out,indent=2))
