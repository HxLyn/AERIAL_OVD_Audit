import os,sys,hashlib,json,time,subprocess,datetime
from pathlib import Path as P
import numpy as np
root=P.cwd();old=root.parent/'_p1_20261217';source=root/'ITC-OVAD';pt=root/'weights/itc_ovad_lae1m.pth'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(P(path).read_bytes())
def now():return datetime.datetime.now().astimezone().isoformat()
def sealed(p):
 p=old/p;assert sha(p)==p.with_suffix('.sha256').read_text().split()[0];return read(p)
def store(p,x):
 p=P(p);assert not p.exists();tmp=p.with_suffix(p.suffix+'.writing');tmp.write_text(json.dumps(x,allow_nan=False));tmp.rename(p)
scales=[800,560,400];dev=sealed('dev/input.json');words=dev['words'];assert len(words)==len(set(words))==20

def model():
 import torch
 sys.path.insert(0,str(source))
 from src.core import YAMLConfig
 from src.nn.backbone.CLIP_encoder.ClipTextBackbone import TextTransformer
 cfg=YAMLConfig(str(source/'configs/itc-ovad/eval_lae1m.yml'))
 # Skip redundant external RN50 initialisation. Both towers MUST load strictly below.
 cfg.yaml_cfg['Multi_modality_Backbone']['image_model']['pretrained']=False
 initial=TextTransformer.init_parameters
 TextTransformer.init_parameters=lambda self:None
 try: net=cfg.model
 finally:TextTransformer.init_parameters=initial
 weights=torch.load(pt,map_location='cpu',weights_only=True)['model']
 assert set(net.state_dict())==set(weights)
 print('strict',net.load_state_dict(weights,strict=True),len(weights),flush=True)
 net.eval().cuda();post=cfg.postprocessor;assert post.use_focal_loss and not post.remap_mscoco_category;post.num_top_queries=300;post.eval()
 return net,post

def run(split,us,smoke=False):
 import torch,cv2
 cv2.setNumThreads(1);torch.manual_seed(20261217)
 assert split in ['dev','test'] and all(u in scales for u in us)
 if split=='test':assert sha('dev/itc.lock.json')==P('dev/itc.lock.sha256').read_text().strip() and read('dev/itc.lock.json')['eligible']
 git=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip();assert git=='a9cf52850fead3447c6a9c8ae1c00634a088e4cf';assert not subprocess.check_output(['git','-C',str(source),'diff','HEAD','--name-only'])
 h=sha(pt);assert h=='8f86c9f38bf9aa8b09d0cf87900194b02ba1e9f1854f471c433a7c374cb64c59'
 print(now(),split,us,'gpu',os.environ['CUDA_VISIBLE_DEVICES'],torch.cuda.get_device_name(),flush=True)
 net,post=model();geom='dev/images.json' if split=='dev' else 'test/geometry.json';assert sha(old/geom)==sealed(split+'/input.json')['files'][geom];geo=read(old/geom)
 for u in us:
  dr=root.parent/'_r5_20261213'/f'canvas/{u}_800' if split=='dev' else old/f'canvas/{u}'
  gt=read(dr/'val.json');images=gt['images'];assert len(images)==len(geo)==(586 if split=='dev' else 11738)
  assert {v['id']:v['name'] for v in gt['categories']}==dict(enumerate(words,1));assert sha(dr/'val.json')==read(old/split/f'lft{u}.score.json')['gt']
  out=P(split)/f'itc{u}.json';assert smoke or not out.exists();batch=8;cover=[];t=time.time();part=out.with_suffix('.part');f=None if smoke else part.open('x');count=0
  if f:f.write('[')
  for off in range(0,len(images),batch):
   xs=images[off:off+batch];arr=[]
   for x in xs:
    i=x['id'];g=geo[i];assert i==g[0] and P(g[1]).stem==P(x['file_name']).stem
    buf=(dr/x['file_name']).read_bytes();assert hashlib.sha256(buf).hexdigest()==(g[4+2*scales.index(u)] if split=='dev' else g[3][str(u)][1]);im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR);assert im.shape==(800,800,3);arr.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
   with torch.no_grad():
    inp=torch.from_numpy(np.stack(arr)).permute(0,3,1,2).contiguous().cuda().float()/255
    y=net(inp,None,[words]*len(xs));z=y['pred_logits'];assert z.shape[:2]==(len(xs),500) and z.shape[2] in (20,21) and torch.isfinite(z).all()
    if off==0: print('logits',z.shape,'max',z.sigmoid().amax((0,1)).tolist(),flush=True)
    y['pred_logits']=z[:,:,:20];pred=post(y,torch.full((len(xs),2),800.,device='cuda'));assert len(pred)==len(xs)
   rows=[]
   for x,p in zip(xs,pred):
    boxes=p['boxes'].cpu().tolist();labels=p['labels'].cpu().tolist();scores=p['scores'].cpu().tolist();assert len(boxes)==len(labels)==len(scores)==300 and min(labels)>=0 and max(labels)<20 and scores==sorted(scores,reverse=True)
    cover.append([x['id'],x['file_name'],len(boxes)])
    for (l,t0,r,b),c,s in zip(boxes,labels,scores):rows.append(dict(image_id=x['id'],category_id=c+1,score=s,bbox=[l,t0,r-l,b-t0]))
   if smoke:print(rows[0]);return
   if count:f.write(',')
   f.write(json.dumps(rows,allow_nan=False,separators=(',',':'))[1:-1]);count+=len(rows)
   if off%400==0:print(now(),u,len(cover),count,flush=True)
  f.write(']');f.close();assert len(cover)==len(images);part.rename(out)
  store(out.with_suffix('.ok'),dict(sha=sha(out),covered=cover,boxes=count,seconds=time.time()-t,finished=now(),weights=h,code=git,adapter=sha(__file__),plan=sha('PLAN.md'),words=words,channels=z.shape[-1],torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],batch=batch,peak_mib=torch.cuda.max_memory_allocated()/2**20));print(now(),'done',out,count,flush=True)
if __name__=='__main__':run(sys.argv[1],[int(s) for s in sys.argv[2:] if s.isdigit()] or scales,'smoke' in sys.argv)
