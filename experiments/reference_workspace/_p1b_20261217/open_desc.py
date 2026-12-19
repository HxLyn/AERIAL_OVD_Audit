from itc import *
from check_open import cfg
import torch,cv2
from mmrotate.utils import register_all_modules
from mmrotate.registry import MODELS
from mmdet.structures import DetDataSample
import M_AD.models.detectors.Flex_Rtmdet_v3_1_formal as mod
from mmdet.utils import register_all_modules as regdet
regdet(init_default_scope=False);register_all_modules(init_default_scope=True)
cv2.setNumThreads(1);torch.manual_seed(20261217)
meta=read('open_meta.json');assert sha('weights/open_state.pth')==meta['state'] and sha('weights/open_text.npy')==meta['text']
emb=np.load('weights/open_text.npy',allow_pickle=False)
support={w:{'text_embeds':emb[i]} for i,w in enumerate(words)}
# Constructor expects a visual field even in text mode. Pass only text to prompt_predict.
obj={w:{**v,'visual_embeds':np.zeros((1,1024),'f')} for w,v in support.items()}
lookup={'norm':{w:w for w in words},'neg':{'neg_dict':{}},'support':obj,'pca':{}}
mc=cfg.model;mc.pop('support_feat_dict');mc.update(support_feat_dict={'Data2_DIOR_R':'support'},val_support_classes=words,val_dataset_flag='Data2_DIOR_R',neg_support_data='neg',pca_meta_pth='pca',normalized_class_dict='norm',support_type='text');mc.backbone.init_cfg=None
mc.test_cfg.update(score_thr=.001,max_per_img=300)
orig=mod.pklload;mod.pklload=lambda key:lookup[key]
try:net=MODELS.build(mc)
finally:mod.pklload=orig
state=torch.load('weights/open_state.pth',map_location='cpu',weights_only=True)
print(net.load_state_dict(state,strict=True),len(state),mc.test_cfg,mc.data_preprocessor,flush=True)
net=net.eval().cuda()
@torch.no_grad()
def predict(xs,arr,smoke):
 samples=[DetDataSample(metainfo=dict(ori_shape=(800,800),img_shape=(800,800),scale_factor=(1.,1.),img_id=x['id'])) for x in xs]
 data=net.data_preprocessor(dict(inputs=[torch.from_numpy(im).permute(2,0,1) for im in arr],data_samples=samples),False)
 inp=data['inputs'];assert inp.shape==(len(xs),3,800,800)
 np.random.seed(20261217)
 out=net.prompt_predict(net.prompt_extract_feats(inp),inp,data['data_samples'],support_type='text',support_shot=8,val_support_data=support,val_name2id=dict(zip(words,range(20))),val_using_aux=False,rescale=True)
 assert len(xs)==len(out);rows=[];cover=[]
 for x,y in zip(xs,out):
  p=y.pred_instances.cpu();b=getattr(p.bboxes,'tensor',p.bboxes);assert b.shape==(len(p),5) and len(p)<=300
  cx,cy,w,h,a=b.unbind(1);dx=(w*a.cos().abs()+h*a.sin().abs())/2;dy=(w*a.sin().abs()+h*a.cos().abs())/2
  boxes=torch.stack([cx-dx,cy-dy,2*dx,2*dy],1);assert torch.isfinite(boxes).all() and (boxes[:,2:]>0).all()
  if smoke and len(b):
   for r,bb in zip(b.numpy(),boxes.numpy()):
    poly=cv2.boxPoints(((float(r[0]),float(r[1])),(float(r[2]),float(r[3])),float(np.degrees(r[4]))));np.testing.assert_allclose(np.r_[poly.min(0),np.ptp(poly,0)],bb,rtol=1e-5,atol=.0003)
  assert ((p.labels>=0)&(p.labels<20)).all() and ((p.scores>=0)&(p.scores<=1)).all()
  order=torch.argsort(p.scores,descending=True,stable=True);cover.append([x['id'],x['file_name'],len(p)])
  rows.extend(dict(image_id=x['id'],category_id=c+1,score=s,bbox=bb) for bb,c,s in zip(boxes[order].tolist(),p.labels[order].tolist(),p.scores[order].tolist()))
 return rows,cover

def run(split,us,smoke=False):
 assert split in ['dev','test'] and all(u in scales for u in us)
 if split=='test':
  lock=read('dev/openrsd.lock.json');assert sha('dev/openrsd.lock.json')==P('dev/openrsd.lock.sha256').read_text().strip() and not lock['eligible'] and sha('dev/openrsd.lock.json')=='db38435054ff1ccb85595e251b43e7b2940a3d311bd4220118eb7bf8b79e7c5a' and lock['openrsd']==sha('openrsd.py') and sha('OPEN_DESCRIPTIVE.md')==P('desc.sha256').read_text().split()[0] and lock['plan']==sha('OPEN_PLAN.md')
 geom='dev/images.json' if split=='dev' else 'test/geometry.json';assert sha(old/geom)==sealed(split+'/input.json')['files'][geom];geo=read(old/geom)
 for u in us:
  dr=root.parent/'_r5_20261213'/f'canvas/{u}_800' if split=='dev' else old/f'canvas/{u}'
  gt=read(dr/'val.json');images=gt['images'];assert len(images)==len(geo)==(586 if split=='dev' else 11738)
  assert {v['id']:v['name'] for v in gt['categories']}==dict(enumerate(words,1));assert sha(dr/'val.json')==read(old/split/f'lft{u}.score.json')['gt']
  out=P(split)/f'openrsd{u}.json';assert smoke or not out.exists();batch=8;cover=[];t=time.time();part=out.with_suffix('.part');f=None if smoke else part.open('x');count=0
  if f:f.write('[')
  for off in range(0,len(images),batch):
   xs=images[off:off+batch];arr=[]
   for x in xs:
    i=x['id'];g=geo[i];assert i==g[0] and P(g[1]).stem==P(x['file_name']).stem
    buf=(dr/x['file_name']).read_bytes();assert hashlib.sha256(buf).hexdigest()==(g[4+2*scales.index(u)] if split=='dev' else g[3][str(u)][1]);im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR);assert im.shape==(800,800,3);arr.append(im)
   rows,cov=predict(xs,arr,smoke);cover+=cov
   if smoke:
    print('HBB OK',cov,rows[:2]);print('GT',[(a['category_id'],a['bbox']) for a in gt['annotations'] if a['image_id']==0][:3]);return
   if count and rows:f.write(',')
   f.write(json.dumps(rows,allow_nan=False,separators=(',',':'))[1:-1]);count+=len(rows)
   if off%400==0:print(now(),u,len(cover),count,flush=True)
  f.write(']');f.close();assert len(cover)==len(images);part.rename(out)
  store(out.with_suffix('.ok'),dict(sha=sha(out),covered=cover,boxes=count,seconds=time.time()-t,finished=now(),weights=meta['state'],meta=sha('open_meta.json'),adapter=sha(__file__),plan=sha('OPEN_PLAN.md'),words=words,torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],batch=batch,peak_mib=torch.cuda.max_memory_allocated()/2**20));print(now(),'done',out,count,flush=True)
if __name__=='__main__':run(sys.argv[1],[int(s) for s in sys.argv[2:] if s.isdigit()] or scales,'smoke' in sys.argv)
