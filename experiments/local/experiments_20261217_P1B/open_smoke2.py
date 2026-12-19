"""CPU interface check, NOT an experiment. No trained weights or dataset inputs used."""
import os,sys
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from check_open import *
import torch,numpy as np
from mmrotate.utils import register_all_modules
from mmrotate.registry import MODELS
from mmdet.structures import DetDataSample
import M_AD.models.detectors.Flex_Rtmdet_v3_1_formal as mod
from mmdet.utils import register_all_modules as regdet
regdet(init_default_scope=False);register_all_modules(init_default_scope=True)
from itc import words
np.random.seed(42);torch.manual_seed(42)
# Simulate types/shapes only. Never read training pickle files in this check.
obj={w:{'text_embeds':np.random.randn(8,768).astype('f'),'visual_embeds':np.zeros((1,1024),'f')} for w in words}
lookup={'norm':{w:w for w in words},'neg':{'neg_dict':{}},'support':obj,'pca':{}}
mc=cfg.model;mc.pop("support_feat_dict");mc.update(support_feat_dict={'Data2_DIOR_R':'support'},val_support_classes=words,val_dataset_flag='Data2_DIOR_R',neg_support_data='neg',pca_meta_pth='pca',normalized_class_dict='norm',support_type='text');mc.backbone.init_cfg=None
mc.test_cfg.update(score_thr=.001,max_per_img=300,nms_pre=64)
orig=mod.pklload;mod.pklload=lambda key:lookup[key]
try:net=MODELS.build(mc).eval()
finally:mod.pklload=orig
print('STRUCTURAL CHECK ONLY: model built',type(net).__name__,sum(x.numel() for x in net.parameters()),flush=True)
with torch.no_grad():
 data=net.data_preprocessor(dict(inputs=[torch.zeros((3,800,800),dtype=torch.uint8)],data_samples=[DetDataSample(metainfo=dict(ori_shape=(800,800),img_shape=(800,800),scale_factor=(1.,1.),img_id=0))]),False)
 inp=data['inputs'];assert inp.shape==(1,3,800,800)
 out=net.prompt_predict(net.prompt_extract_feats(inp),inp,data['data_samples'],support_type='text',support_shot=8,val_support_data={k:{'text_embeds':v['text_embeds'][:8]} for k,v in obj.items()},val_name2id=dict(zip(words,range(20))),val_using_aux=False,rescale=True)
 pred=out[0].pred_instances;boxes=pred.bboxes;boxes=getattr(boxes,'tensor',boxes);assert boxes.shape==(len(pred),5) and 0<len(pred)<=300 and pred.labels.min()>=0 and pred.labels.max()<20
 cx,cy,w,h,a=boxes.unbind(1);dx=(w*a.cos().abs()+h*a.sin().abs())/2;dy=(w*a.sin().abs()+h*a.cos().abs())/2
 hbb=torch.stack([cx-dx,cy-dy,2*dx,2*dy],1);assert torch.isfinite(hbb).all();print('SYNTHETIC INTERFACE OK',tuple(inp.shape),tuple(boxes.shape),tuple(hbb.shape))

