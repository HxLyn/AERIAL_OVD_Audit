import mmengine,mmengine.dist,sys,os
sys.path.insert(0,os.path.abspath('OpenRSD'))
import mmcv,mmdet,mmrotate
from mmcv.ops import box_iou_rotated,nms_rotated,RoIAlignRotated
print(mmcv.__version__,mmengine.__version__,mmdet.__version__,mmrotate.__version__,mmdet.__file__)
from mmengine.config import Config
cfg=Config.fromfile('OpenRSD/M_configs/Step3_A12_SelfTrain/A12_flex_rtm_v3_1_self_training_Labelver5.py',import_custom_modules=False)
print(cfg.model.type,cfg.model.test_cfg)
import importlib
for name in cfg.custom_imports.imports:
 try:importlib.import_module(name);print('OK',name)
 except Exception as e: print('Failed',name,repr(e))
