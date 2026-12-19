from pathlib import Path as P
import csv, hashlib, json, itertools, numpy as np
R=P('results'); B=P('../experiments_20261217_P1/results')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def ci(x):return [float(x[0]),*np.quantile(x[1:2001],[.025,.975]).tolist()]
def check_files(manifest):
 lines=(R/manifest).read_text().splitlines();count=0
 for line in lines:
  digest,name=line.split('  ',1);p=R/name
  if not p.is_file():p=P(name)
  if p.is_file():
   assert h(p)==digest,p;count+=1
 print(manifest,h(R/manifest),count,'of',len(lines),'also present and verified locally')
assert h(R/'dev/openrsd.lock.json')=='db38435054ff1ccb85595e251b43e7b2940a3d311bd4220118eb7bf8b79e7c5a'
assert not read(R/'dev/openrsd.lock.json')['eligible']
assert h(R/'open_inputs.json')==read(R/'open_meta.json')['inputs']
check_files('final.sha256')
if (R/'open_final.sha256').is_file():check_files('open_final.sha256')
rows=[];contrasts={};names=['lft','zs','yolo','itc','openrsd'];ids=np.array(list(itertools.combinations(range(20),5)))
def precision_at(data,t):
 values=[]
 for c,n in enumerate(data['ngt'].sum(1),1):
  tp=np.cumsum((data[str(c)][1]>>t)&1,dtype=float);prec=tp/np.arange(1,len(tp)+1);env=np.r_[np.maximum.accumulate(prec[::-1])[::-1],0.]
  values.append(env[np.searchsorted(tp/n,np.linspace(0,1,101))].mean()*100)
 return np.mean(values)
for s in ('dev','test'):
 A={}
 for u in [800,560,400]:
  if not (R/s/f'openrsd{u}.score.npz').exists():continue
  gt=None;A[u]={}
  for k in names:
   p=(R if k in names[-2:] else B)/s/f'{k}{u}.score.npz';info=read(p.with_suffix('.json'));assert h(p)==info['npz'];gt=gt or info['gt'];assert info['gt']==gt
   if k in names[-2:]:
    ok=read(R/s/f'{k}{u}.ok');assert ok['sha']==info['pred'] and info['invalid']==0
    assert ok['adapter']==h(P('itc.py' if k=='itc' else ('openrsd.py' if s=='dev' else 'open_desc.py')))
    if k=='openrsd':assert ok['meta']==h(R/'open_meta.json') and ok['weights']==read(R/'open_meta.json')['state']
   data=np.load(p);ap=data['ap'];A[u][k]=ap.mean(1);rows.append([s,u,k,info['images'],info['boxes'],ap[0].mean(),precision_at(data,0),precision_at(data,5)])
   if k in names[-2:]:
    scores=ap[0][ids].mean(1);ref=np.stack([np.load(B/s/f'{x}{u}.score.npz')['ap'][0][ids].mean(1) for x in names[:3]])
    n=int((scores>ref.max(0)+1e-10).sum());record=read(R/('open_local_replay.json' if k=='openrsd' else 'local_replay.json'))[s+str(u)]
    assert n==record['winners'][3] and abs(record['AP50']-rows[-1][-2])<1e-9
    contrasts[f'{s}_{u}_{k}']=dict(vs_lft=ci(A[u][k]-A[u]['lft']),wins_vs_original_pool=n)
 if 400 in A and 800 in A:
  drop={k:A[400][k]-A[800][k] for k in names}
  contrasts[s+'_400_minus_800']={k:dict(change=ci(drop[k]),relative_to_lft=ci(drop[k]-drop['lft'])) for k in names}
for r in rows:print(*r[:3],*[round(v,3) for v in r[5:]])
with (R/'model_summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['split','content_px','model','images','exported_predictions','AP','AP50','AP75']);w.writerows(rows)
(R/'model_contrasts.json').write_text(json.dumps(contrasts,indent=2))
