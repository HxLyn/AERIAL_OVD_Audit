# Copyright (c) OpenMMLab. All rights reserved.
"""Crop windows centred on *sub-resolvable* objects (C4 of the budget plan).

Motivation (measured on these benchmarks, see HANDOFF_20261031 §2.2/§2.3):

* the localisation error of LAE-DINO is an **absolute** ~1 px floor that does not
  grow with object size, so the *relative* error of a 12 px object is ~8 % and
  its median IoU sits right at the AP75 threshold;
* on a 1024 px image the official pipeline trains with a 480-800 jitter, which
  puts ~25 % of DOTAv2 objects **below one stride-8 cell**;
* upscaling the whole image (the D1 arm) fixes that but costs 1.65x compute and
  also enlarges the objects that were already resolvable.

This transform keeps the compute budget **fixed** and reallocates it: with
probability ``prob`` it crops a window centred on an object whose size is below
``max_object_size`` px (i.e. R = size / 8 below ``max_object_size / 8``), and the
downstream ``RandomChoiceResize`` then brings that window to the usual input
size, magnifying the objects inside it.

``mode='random'`` is the size-blind control: the same window size, a random
location.  If the control gains as much as the targeted version, the effect is
plain crop augmentation and not budget reallocation.
"""
from typing import Optional, Tuple

import numpy as np
from mmcv.transforms import BaseTransform
from mmengine.registry import TRANSFORMS


@TRANSFORMS.register_module()
class ResolvabilityCrop(BaseTransform):
    """Crop around objects smaller than ``max_object_size`` pixels.

    Args:
        prob (float): probability of taking the crop path.  0 disables the
            transform entirely (identity), which is the default so that every
            existing config is unaffected.
        crop_size (tuple[int, int]): min / max side length of the square
            window, in pixels of the current image.
        max_object_size (float): objects with ``sqrt(w * h)`` below this are
            treated as sub-resolvable and used as crop anchors.
        mode (str): ``'small'`` (targeted) or ``'random'`` (size-blind control).
        center_jitter (float): uniform jitter of the window centre, as a
            fraction of the window side, so repeated crops of the same object
            are not identical.
        max_tries (int): how many anchors to try before giving up.
        allow_negative_crop (bool): keep a window without any GT.
        bbox_clip_border (bool): clip boxes to the new image boundary.
        min_gt (int): minimum number of GT boxes a window must contain.
    """

    def __init__(self,
                 prob: float = 0.0,
                 crop_size: Tuple[int, int] = (512, 640),
                 max_object_size: float = 24.0,
                 mode: str = 'small',
                 center_jitter: float = 0.25,
                 max_tries: int = 6,
                 allow_negative_crop: bool = False,
                 bbox_clip_border: bool = True,
                 min_gt: int = 1):
        assert 0.0 <= prob <= 1.0
        assert crop_size[0] > 0 and crop_size[0] <= crop_size[1]
        assert mode in ('small', 'large', 'random')
        self.prob = float(prob)
        self.crop_size = tuple(int(v) for v in crop_size)
        self.max_object_size = float(max_object_size)
        self.mode = mode
        self.center_jitter = float(center_jitter)
        self.max_tries = int(max_tries)
        self.allow_negative_crop = bool(allow_negative_crop)
        self.bbox_clip_border = bool(bbox_clip_border)
        self.min_gt = int(min_gt)

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _as_tensor(bboxes):
        return bboxes.tensor if hasattr(bboxes, 'tensor') else bboxes

    def _window(self, h: int, w: int, anchor: Optional[np.ndarray]):
        side = int(np.random.randint(self.crop_size[0], self.crop_size[1] + 1))
        side = min(side, h, w)
        if anchor is None:
            cy = np.random.uniform(0, h)
            cx = np.random.uniform(0, w)
        else:
            jitter = self.center_jitter * side
            cy = anchor[1] + np.random.uniform(-jitter, jitter)
            cx = anchor[0] + np.random.uniform(-jitter, jitter)
        y1 = int(np.clip(round(cy - side / 2), 0, h - side))
        x1 = int(np.clip(round(cx - side / 2), 0, w - side))
        return y1, x1, side

    def _crop_at(self, results: dict, y1: int, x1: int,
                 side: int) -> Optional[dict]:
        """Mirror of ``RandomCrop._crop_data`` with an explicit offset."""
        out = results  # mutate in place, same contract as mmdet transforms
        img = out['img']
        y2, x2 = y1 + side, x1 + side

        homography = np.array([[1, 0, -x1], [0, 1, -y1], [0, 0, 1]],
                              dtype=np.float32)
        if out.get('homography_matrix', None) is None:
            out['homography_matrix'] = homography
        else:
            out['homography_matrix'] = homography @ out['homography_matrix']

        out['img'] = img[y1:y2, x1:x2, ...]
        out['img_shape'] = out['img'].shape[:2]

        if out.get('gt_bboxes', None) is not None:
            gt = out['gt_bboxes']
            if isinstance(gt, np.ndarray):
                # Plain ndarray boxes, the default for these DIOR pipelines: no
                # .clone/.tensor and no translate_/clip_/is_inside, so mirror them.
                # Degenerate boxes are dropped explicitly -- mmdet's is_inside only
                # checks the centre, so a box clipped flat against the border survives.
                b = gt.astype(np.float32, copy=True)
                b[:, [0, 2]] -= x1
                b[:, [1, 3]] -= y1
                hh, ww = out['img_shape'][:2]
                if self.bbox_clip_border:
                    b[:, [0, 2]] = b[:, [0, 2]].clip(0, ww)
                    b[:, [1, 3]] = b[:, [1, 3]].clip(0, hh)
                cx = 0.5 * (b[:, 0] + b[:, 2])
                cy = 0.5 * (b[:, 1] + b[:, 3])
                valid = ((cx >= 0) & (cx <= ww) & (cy >= 0) & (cy <= hh)
                         & (b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 1))
            else:
                try:
                    bboxes = gt.clone()
                except AttributeError:  # plain tensor input
                    bboxes = type(gt)(gt.tensor.clone())
                bboxes.translate_([-x1, -y1])
                if self.bbox_clip_border:
                    bboxes.clip_(out['img_shape'][:2])
                valid = bboxes.is_inside(out['img_shape'][:2]).numpy()
            if valid.sum() < self.min_gt and not self.allow_negative_crop:
                return None
            out['gt_bboxes'] = (b if isinstance(gt, np.ndarray) else bboxes)[valid]
            for key in ('gt_ignore_flags', 'gt_bboxes_labels',
                        'gt_instances_ids'):
                if out.get(key, None) is not None:
                    out[key] = out[key][valid]

        if out.get('gt_seg_map', None) is not None:
            out['gt_seg_map'] = out['gt_seg_map'][y1:y2, x1:x2]
        return out

    # -------------------------------------------------------------- transform
    def transform(self, results: dict) -> dict:
        if self.prob <= 0 or np.random.rand() >= self.prob:
            return results
        h, w = results['img'].shape[:2]
        boxes = results.get('gt_bboxes', None)

        anchors = []
        if self.mode in ('small', 'large') and boxes is not None and len(boxes):
            arr = self._as_tensor(boxes)
            wh = arr[:, 2:] - arr[:, :2]
            size = np.sqrt(np.clip(wh[:, 0], 0, None) * np.clip(
                wh[:, 1], 0, None))
            if self.mode == 'small':
                pick = np.where(size < self.max_object_size)[0]
                if not len(pick):
                    pick = np.arange(len(size))
            else:
                pick = np.where(size >= self.max_object_size)[0]
                if not len(pick):
                    pick = np.arange(len(size))
            for idx in pick[np.random.permutation(len(pick))]:
                anchors.append(
                    np.array([(arr[idx, 0] + arr[idx, 2]) / 2,
                              (arr[idx, 1] + arr[idx, 3]) / 2]))
            anchors = anchors[:self.max_tries]
        if not anchors:
            anchors = [None]

        for anchor in anchors:
            trial = dict(results)
            y1, x1, side = self._window(h, w, anchor)
            out = self._crop_at(trial, y1, x1, side)
            if out is not None:
                results.update(out)
                return results
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(prob={self.prob}, '
                f'crop_size={self.crop_size}, mode={self.mode!r}, '
                f'max_object_size={self.max_object_size})')
