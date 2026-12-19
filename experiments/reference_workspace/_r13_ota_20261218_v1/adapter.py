from pathlib import Path
import sys,torch,types,importlib
from PIL import Image
from torchvision import transforms as T
root=Path(__file__).resolve().parent
def pkg(name):
 p=types.ModuleType(name)
 p.__path__=[str(root/name.replace('.','/'))]
 p.__package__=name
 sys.modules[name]=p
 if '.' in name:setattr(sys.modules[name.rsplit('.',1)[0]],name.split('.')[-1],p)
for name in ('engine','engine.core','engine.misc','engine.backbone','engine.deim','engine.backbone.CLIP_encoder'):
 pkg(name)
sys.path.append('/opt/conda/envs/mbseed/lib/python3.10/site-packages')
import engine.core
from engine.core.workspace import register,create,GLOBAL_CONFIG
engine.core.register=register
engine.core.create=create
from engine.core.yaml_utils import load_config,merge_config
from engine.deim import deim,hybrid_encoder,deim_decoder,multi_modality_backbone,postprocessor
def load():
 cfg=load_config('configs/OTA-Det/OTA-Det-L/OTADet_dinov3_l_OTAMix.yml')
 cfg['Multi_modality_Backbone']['tokenizer_model']='local-dir:./compat_siglip'
 merged=merge_config(cfg,inplace=False,overwrite=False)
 net=create(cfg['model'],merged)
 pp=create(cfg['postprocessor'],merged)
 ck=torch.load('ckpts/OTA-Det-L.pth',map_location='cpu')
 key='ema' if 'ema' in ck else 'model'
 print(key, net.load_state_dict(ck['ema']['module'] if key=='ema' else ck[key],strict=True),pp,flush=True)
 return net.deploy().eval().cuda(),pp.deploy().eval().cuda()
tf=T.Compose([T.Resize([800,800]),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
def prep(p):
 with Image.open(p) as im:
  assert im.size==(800,800)
  return tf(im.convert('RGB'))
@torch.no_grad()
def predict(net,pp,xs,words):
 n=len(xs)
 out=net(torch.stack(xs).cuda(),captions_batch=[words[:] for _ in xs],caption_padding_mask=[torch.ones(20,dtype=torch.bool,device='cuda') for _ in xs])
 assert out['pred_logits'].shape[-1]==20
 return pp(out,torch.full((n,2),800,device='cuda'))
if __name__=='__main__':
 import json
 net,pp=load()
 dr=root.parent/'_r5_20261213/canvas/400_800'
 gt=json.loads((dr/'val.json').read_bytes())
 words=[c['name'] for c in gt['categories']]
 xs=[prep(dr/im['file_name']) for im in gt['images'][:2]]
 for size in [1,2]:
  labels,boxes,scores=predict(net,pp,xs[:size],words)
  print(labels.shape,labels[0,:4],boxes[0,:4],scores[0,:4])

