from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS

@TRANSFORMS.register_module()
class R13IdentityGeometry(BaseTransform):
    def transform(self, results):
        assert results['img'].shape[:2] == results['img_shape']
        results['scale_factor'] = (1.0, 1.0)
        results['scale'] = (results['img_shape'][1], results['img_shape'][0])
        results['keep_ratio'] = True
        return results
