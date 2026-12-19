"""Frozen exploratory extension with official OTA-Det-L weights and original DIOR canvases."""
from pathlib import Path as P
import os,sys,json,hashlib,time,subprocess,itertools,datetime
import numpy as np
import cv2
A=P(__file__).resolve().parent
C=A.parent
G=C/'_r13_20261218_v3'
D=C/'_p1_20261217'
R=C/'_r5_20261213'
I=C/'_p1b_20261217'
ASSETS=A/'ckpts'
MODELS=['lft','zs','yolo','itc','ota']
SIDES=[400,800]
os.environ.update(YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',HF_HUB_OFFLINE='1',
 TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false')
cv2.setNumThreads(1)
def now():return datetime.datetime.now().astimezone().isoformat()
def read(p):return json.loads(P(p).read_bytes())
def sha(p):
 h=hashlib.sha256()
 with P(p).open('rb') as f:
  for v in iter(lambda:f.read(4194304),b''):h.update(v)
 return h.hexdigest()
def save(p,x):
 p=P(p);p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x') as f:json.dump(x,f,allow_nan=False,separators=(',',':'))
def verify():
 plan=read(A/'PLAN.json')
 assert sha(A/'PLAN.json')==(A/'PLAN.sha256').read_text().strip()
 for n,h in plan['code'].items():assert sha(A/n)==h,n
 for n,h in plan['assets'].items():assert sha(ASSETS/n)==h,n
 for n,h in plan['helpers'].items():assert sha(n)==h,n
 return plan
def folder(split,u):return R/f'canvas/{u}_800' if split=='dev' else D/f'canvas/{u}'
def dest(split,u,smoke=False):return A/('smoke' if smoke else split)/f'ota{u}'
def infer(split,u,smoke=False):
 import torch
 import adapter
 plan=verify();u=int(u)
 assert u in SIDES and split in ['dev','test']
 if split=='test':
  assert sha(A/'dev_lock.json')==(A/'dev_lock.sha256').read_text().strip()
  for n,h in read(A/'dev_lock.json')['files'].items():assert sha(n)==h,n
 gt=read(folder(split,u)/'val.json');words=[v['name'] for v in gt['categories']]
 assert words==read(D/'dev/input.json')['words']
 assert [v['id'] for v in gt['categories']]==list(range(1,21))
 ims=gt['images'][:2] if smoke else gt['images']
 assert len(gt['images'])==(586 if split=='dev' else 11738)
 out=dest(split,u,smoke);out.parent.mkdir(exist_ok=True,parents=True)
 if out.with_suffix('.ok').exists():
  info=read(out.with_suffix('.ok'));assert info['plan']==sha(A/'PLAN.json')
  assert sha(info['prediction'])==info['sha'];return
 torch.manual_seed(20261218);start=time.monotonic()
 net,pp=adapter.load()
 assert pp.num_top_queries==300
 tokens=net.backbone.tokenizer(words).tolist()
 assert [[v for v in row if v!=0] for row in tokens]==read(A/'reference_tokens.json')
 opts=dict(batch=8,precision='fp32',score_source='caption',topk=300)
 shard=int(os.environ.get('SHARD','0'))
 if split=='test':
  assert shard in [0,1]
  cut=8*((len(ims)+15)//16)
  ims=ims[:cut] if shard==0 else ims[cut:]
  out=out.with_name(out.name+f'_part{shard}')
  if out.with_suffix('.ok').exists():
   info=read(out.with_suffix('.ok'));assert info['plan']==sha(A/'PLAN.json') and sha(info['prediction'])==info['sha'];return
 target=out.with_suffix('.json');part=out.with_suffix('.json.part')
 assert not target.exists() and not part.exists()
 cover=[];total=0;input_hashes=[]
 print(now(),'INFER',split,u,smoke,'gpu',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
 with part.open('x') as f:
  f.write('[')
  for off in range(0,len(ims),8):
   batch=ims[off:off+8];xs=[]
   for im in batch:
    p=folder(split,u)/im['file_name'];x=adapter.prep(p)
    input_hashes.append([im['id'],sha(p)]);xs.append(x)
   labels,boxes,scores=adapter.predict(net,pp,xs,words)
   assert labels.shape==scores.shape==(len(batch),300) and boxes.shape==(len(batch),300,4)
   assert labels.min()>=0 and labels.max()<20 and torch.isfinite(scores).all() and torch.isfinite(boxes).all()
   block=[]
   for im,ls,bs,ss in zip(batch,labels.tolist(),boxes.tolist(),scores.tolist()):
    bb=[[*b,s,c] for b,s,c in zip(bs,ss,ls)]
    cover.append([im['id'],im['file_name'],len(bb)])
    for l,t,rt,b,s,c in bb:
     assert c==int(c) and 0<=c<20 and np.isfinite([l,t,rt,b,s,c]).all()
     block.append(dict(image_id=im['id'],category_id=int(c)+1,score=s,bbox=[l,t,rt-l,b-t]))
   if total and block:f.write(',')
   f.write(json.dumps(block,allow_nan=False,separators=(',',':'))[1:-1]);total+=len(block)
   if off%400==0:print(now(),split,u,off,total,flush=True)
  f.write(']')
 part.rename(target)
 save(out.with_suffix('.ok'),dict(at=now(),seconds=time.monotonic()-start,prediction=str(target),
  sha=sha(target),covered=cover,weights=plan['assets']['OTA-Det-L.pth'],tokens=tokens,
  gt=sha(folder(split,u)/'val.json'),plan=sha(A/'PLAN.json'),script=sha(__file__),smoke=smoke,
  words=words,input_hashes=input_hashes,options=opts,task='bbox'))
 print(now(),'INFERENCE_DONE',split,u,smoke,flush=True)
def score(split,u):
 verify();u=int(u)
 sys.path.insert(0,str(G));import geometry
 geometry.A=A
 geometry.folder=lambda split,mode:folder(split,int(mode))
 geometry.dest=lambda split,k,mode,smoke=False:dest(split,int(mode),smoke)
 geometry.score(split,'ota',str(u))
def apfile(split,k,u):
 if k=='ota':return dest(split,u).with_suffix('.ap.npz')
 if k=='itc':return I/f'{split}/itc{u}.score.npz'
 return D/f'{split}/{k}{u}.score.npz'
def arrays(split,u):
 x=np.stack([np.load(apfile(split,k,u))['ap'][:(1 if split=='dev' else 2001)] for k in MODELS],-1)
 assert x.shape==(2001,20,5) or (split=='dev' and x.shape==(1,20,5))
 return x
def inventories():
 q=list(itertools.combinations(range(20),5));Q=np.zeros((len(q),20))
 for i,ss in enumerate(q):Q[i,list(ss)]=.2
 assert len(q)==15504
 return q,Q
def winner(x):return np.argmax(x>=np.max(x,axis=-1,keepdims=True)-1e-10,axis=-1)
def lock():
 verify();q,Q=inventories();base=arrays('dev',800)[0];files={};decisions={}
 for u in SIDES:
  x=arrays('dev',u)[0]
  for count in [4,5]:
   g=int(winner(base[:,:count].mean(0)));scores=Q@x[:,:count];chosen=winner(scores)
   decisions[f'{count}_{u}']=dict(default=g,chosen=chosen.tolist(),dev_ap=x[:,:count].mean(0).tolist(),
    selected=np.bincount(chosen,minlength=count).tolist(),
    dev_gain=float((scores[np.arange(len(q)),chosen]-scores[:,g]).mean()))
  for k in MODELS:
   f=apfile('dev',k,u);files[str(f)]=sha(f)
  for suffix in ['.ok','.score.json']:
   f=dest('dev',u).with_suffix(suffix);files[str(f)]=sha(f)
 for n in ['PLAN.json','candidate.py','controller.py']:
  files[str(A/n)]=sha(A/n)
 save(A/'dev_lock.json',dict(at=now(),files=files,decisions=decisions,inventories=q,
  diagnostic=True,test_already_observed_for_original_candidates=True))
 (A/'dev_lock.sha256').write_text(sha(A/'dev_lock.json'))
 print(now(),'DEV_LOCKED',sha(A/'dev_lock.json'),flush=True)
def summarize():
 verify();d=read(A/'dev_lock.json');q,Q=inventories();results={}
 for u in SIDES:
  x=arrays('test',u);assert x.shape==(2001,20,5)
  for count in [4,5]:
   a=d['decisions'][f'{count}_{u}'];g=a['default'];ch=np.array(a['chosen'])
   z=Q@x[0,:,:count];gain=z[np.arange(len(q)),ch]-z[:,g];sw=ch!=g
   coeff=Q.T@(np.eye(count)[ch]-np.eye(count)[np.full(len(q),g)])/len(q)
   boot=np.einsum('bij,ij->b',x[1:,:,:count],coeff)
   np.testing.assert_allclose((x[0,:,:count]*coeff).sum(),gain.mean(),rtol=0,atol=1e-10)
   results[f'{count}_{u}']=dict(models=MODELS[:count],dev=a,test_ap=x[0,:,:count].mean(0).tolist(),
    default=MODELS[g],gain=float(gain.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
    switches=int(sw.sum()),harmful=int(((gain< -1e-10)&sw).sum()))
  original=np.array(d['decisions'][f'4_{u}']['chosen'])
  ota=(ch==4)
  def effect(ch1,ch0,mask):
   if not mask.any():return None
   diff=np.eye(5)[ch1]-np.eye(5)[ch0]
   point=(z*diff).sum(1)[mask]
   coef=Q[mask].T@diff[mask]/mask.sum()
   est=np.einsum('bij,ij->b',x,coef)
   np.testing.assert_allclose(point.mean(),est[0],atol=1e-10)
   return dict(n=int(mask.sum()),point=float(est[0]),ci95=np.quantile(est[1:],[.025,.975]).tolist(),harmful=int((point < -1e-10).sum()))
  fixed=np.full_like(ch,d['decisions'][f'4_{u}']['default'])
  allq=np.ones_like(ota,dtype=bool)
  results[f'diagnostic_{u}']=dict(ota_selected=int(ota.sum()),selected_vs_original_default=effect(ch,fixed,ota),
    selected_vs_four_choices=effect(ch,original,ota),expanded_vs_four_choices=effect(ch,original,allq),
    expanded_vs_original_default=effect(ch,fixed,allq),test_best=np.bincount(winner(z),minlength=5).tolist())
  gap=(x[:,:,4]-x[:,:,0]).mean(1)
  results[f'ota_minus_lft_{u}']=dict(point=float(gap[0]),ci95=np.quantile(gap[1:],[.025,.975]).tolist())
 save(A/'candidate_results.json',dict(at=now(),diagnostic=True,results=results,
  limitations=['New candidate added after original test analysis. No independent validation claim.',
   'Same original DIOR development and test split. No geographic holdout.',
   'OTA-Mix includes DIOR-RSVG. Image-level training overlap remains unresolved.',
   'Candidate is retained and reported irrespective of development performance.']))
 print('SUMMARY_READY',flush=True)
if __name__=='__main__':
 action=sys.argv[1]
 if action=='infer':infer(sys.argv[2],sys.argv[3],smoke='smoke' in sys.argv)
 elif action=='score':score(sys.argv[2],sys.argv[3])
 elif action=='lock':lock()
 elif action=='summarize':summarize()
