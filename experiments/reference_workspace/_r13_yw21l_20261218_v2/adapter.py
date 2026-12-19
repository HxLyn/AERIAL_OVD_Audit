from pathlib import Path as P
import torch, cv2, numpy as np, json, hashlib
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmyolo.registry import MODELS
from mmdet.structures import DetDataSample
import yolo_world
A=P(__file__).resolve().parent
W=A/'ckpts/l_stage2-b3e3dc3f.pth'
H='b3e3dc3fdc654b72dd35dcb4743fe4670718f510798729a057fa457fda4a83f6'
cfgfile=next((A/'YOLO-World-master/configs/pretrain').glob('*_l_vlpan*train_lvis_minival.py'))
def load(words,probe=False):
 words=words+[' ']
 init_default_scope('mmyolo')
 cfg=Config.fromfile(str(cfgfile))
 cfg.model.test_cfg.multi_label=False
 cfg.model.num_test_classes=len(words)
 print('model',cfg.model.test_cfg,flush=True)
 net=MODELS.build(cfg.model)
 if not probe:
  assert hashlib.sha256(W.read_bytes()).hexdigest()==H
  state=torch.load(W,map_location='cpu')['state_dict']
  print('keys',len(state),len(net.state_dict()),flush=True)
  # Only handle deterministic position indices in old transformers checkpoints.
  for k in set(state)^set(net.state_dict()):
   if k.endswith('.embeddings.position_ids'):
    t=state[k] if k in state else net.state_dict()[k]
    assert torch.equal(t,torch.arange(77)[None,:])
    print('deterministic buffer',k)
    if k in state: del state[k]
    else:state[k]=t
  print(net.load_state_dict(state,strict=True),flush=True)
 net.cuda().eval()
 tok=net.backbone.text_model.tokenizer
 tokens=tok(words, padding=True)['input_ids']
 assert len(set(map(tuple,tokens)))==len(words)==21
 with torch.inference_mode():
  feats,mask=net.backbone.forward_text([words])
  assert feats.shape==(1,21,512) and torch.isfinite(feats).all()
  assert mask is None or mask.all()
  torch.testing.assert_close(feats.norm(dim=-1),torch.ones_like(feats[:,:,0]))
 return net,tokens
def prep(p):
 x=cv2.imread(str(p))
 assert x.shape==(800,800,3)
 return torch.from_numpy(cv2.cvtColor(x,cv2.COLOR_BGR2RGB)).permute(2,0,1)
@torch.inference_mode()
def predict(net,xs,words):
 words=words+[' ']
 images=torch.stack(xs).cuda().float()/255.
 samples=[DetDataSample(metainfo=dict(img_shape=(800,800),ori_shape=(800,800),scale_factor=(1.,1.),batch_input_shape=(800,800),texts=words)) for _ in xs]
 results=net.predict(images,samples,rescale=False)
 assert len(results)==len(xs) and net.bbox_head.num_classes==21
 boxes=[]
 for r in results:
  b=r.pred_instances
  data=torch.cat([b.bboxes,b.scores[:,None],b.labels[:,None]],1).cpu().numpy()
  data=data[data[:,5]<20]
  assert len(data)<=300 and np.isfinite(data).all()
  assert (data[:,:4]>=0).all() and (data[:,:4]<=800).all() and (data[:,2:4]>=data[:,:2]).all()
  assert (data[:,4]>=.001).all() and (data[:,4]<=1).all()
  boxes.append(data.tolist())
 return boxes
if __name__=='__main__':
 import sys
 words=json.loads((A.parent/'_p1_20261217/dev/input.json').read_bytes())['words']
 net,t=load(words,probe='probe' in sys.argv)
 print(len(net.state_dict()),words,t)
 x=torch.zeros((3,800,800),dtype=torch.uint8)
 print([len(b) for b in predict(net,[x,x],words)])
