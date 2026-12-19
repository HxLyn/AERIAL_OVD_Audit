# Copyright (c) OpenMMLab. All rights reserved.
"""Hungarian assigner with duplicate positives, parameterised by *trigger*.

Motivation (measured on DOTAv2 val, D1 @1152, see G0_RESULT):

    of 1,081 instances detected at 1024 but missed at 1152, 83% already own a
    well-fitted box (median IoU .82, area ratio 1.01) that the one-to-one
    evaluator hands to an overlapping neighbour.  Raising that box's score is
    worth only +0.22 AP; injecting one extra box per instance is worth +1.17.
    So the missing capability is *a second box for the same object*, which
    one-to-one Hungarian matching never asks the model to produce.

Two things this file keeps strictly separate, because the paper must not
conflate them:

  * **mechanism** -- promote the best free query to a second positive for a
    chosen GT.  Because ``AssignResult.gt_inds`` may repeat a GT index, every
    downstream target builder (``pos_inds = gt_inds > 0``) picks the duplicate
    up for free.
  * **trigger** -- *which* GTs get the extra positive.  This is the ablatable
    part, and it is what distinguishes us from SA-Matching (CVPR'26 Findings),
    which selects by object scale.

    trigger='crowd'  : same-class GT overlap >= crowd_iou   (our default)
    trigger='size'   : sqrt(area) <= size_max_px            (scale-based control,
                                                             the SA-Matching-style
                                                             criterion, same budget)
    trigger='random' : same number of GTs chosen uniformly  (tests whether the
                                                             criterion matters at all,
                                                             or just sparse supervision)
    trigger='off'    : stock Hungarian (control arm; == crowd_iou 1.0)

  Note on the paper: the cross-scale evidence is a *diagnostic* used to decide
  that cardinality is the problem; at training time we use geometric crowding
  as its proxy because it needs no second inference pass.  G1 showed the proxy
  covers 66.0% of the train-side candidates, so it is a good but not exact
  stand-in -- say so in the text.
"""
import torch

from mmdet.registry import TASK_UTILS
from mmdet.structures.bbox import bbox_overlaps

from .hungarian_assigner import HungarianAssigner


@TASK_UTILS.register_module()
class CrowdDupHungarianAssigner(HungarianAssigner):
    """Hungarian assigner + duplicate positive on a trigger-selected GT set.

    Args:
        crowd_iou (float): annotation IoU with another GT of the same class
            above which a GT is considered crowded.  ``>= 1.0`` disables.
        extra_pos (int): extra positives to add per selected GT.
        min_pred_iou (float): the promoted query's predicted box must already
            overlap the GT by at least this much, so we refine a plausible
            duplicate instead of dragging a random far-away query.
        max_extra_ratio (float): safety valve; at most this fraction of all
            queries may be promoted in one image.
        trigger (str): 'crowd' | 'size' | 'random' | 'off'.
        size_max_px (float): for trigger='size', the edge-length threshold
            (sqrt(w*h)); 32 px is the COCO ``small`` boundary.
        rand_seed (int): for trigger='random', deterministic sampling.
    """

    def __init__(self,
                 *args,
                 crowd_iou: float = 0.30,
                 extra_pos: int = 1,
                 min_pred_iou: float = 0.20,
                 max_extra_ratio: float = 0.05,
                 trigger: str = 'crowd',
                 size_max_px: float = 32.0,
                 rand_seed: int = 0,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.crowd_iou = crowd_iou
        self.extra_pos = extra_pos
        self.min_pred_iou = min_pred_iou
        self.max_extra_ratio = max_extra_ratio
        self.trigger = trigger
        self.size_max_px = size_max_px
        self._gen = torch.Generator()
        self._gen.manual_seed(rand_seed)
        self._stat_selected = 0
        self._stat_extra = 0

    # -- helpers ----------------------------------------------------------
    def _crowd_mask(self, gt_bboxes, gt_labels):
        if gt_bboxes.size(0) < 2:
            return torch.zeros(gt_bboxes.size(0), dtype=torch.bool,
                               device=gt_bboxes.device)
        iou_gg = bbox_overlaps(gt_bboxes, gt_bboxes)
        iou_gg.fill_diagonal_(0)
        same_cls = gt_labels[:, None].eq(gt_labels[None, :])
        return (iou_gg * same_cls).max(dim=1).values >= self.crowd_iou

    def _select(self, gt_bboxes, gt_labels):
        num = gt_bboxes.size(0)
        crowd = self._crowd_mask(gt_bboxes, gt_labels)

        if self.trigger == 'crowd':
            return crowd
        if self.trigger == 'size':
            w = (gt_bboxes[:, 2] - gt_bboxes[:, 0]).clamp(min=1e-6)
            h = (gt_bboxes[:, 3] - gt_bboxes[:, 1]).clamp(min=1e-6)
            return (w * h).sqrt() <= self.size_max_px
        if self.trigger == 'random':
            # same *number* as the crowding trigger would pick: this is what
            # makes 'random' a budget-matched control rather than a weaker arm
            n = int(crowd.sum().item())
            if n <= 0 or num <= n:
                return crowd
            perm = torch.randperm(num, generator=self._gen)[:n]
            sel = torch.zeros(num, dtype=torch.bool, device=gt_bboxes.device)
            sel[perm] = True
            return sel
        # 'off' or anything unrecognised
        return torch.zeros(num, dtype=torch.bool, device=gt_bboxes.device)

    # -- main -------------------------------------------------------------
    def assign(self, pred_instances, gt_instances, img_meta=None, **kwargs):
        result = super().assign(pred_instances, gt_instances, img_meta,
                                **kwargs)
        if self.trigger == 'off' or self.crowd_iou >= 1.0 or self.extra_pos <= 0:
            return result

        num_gts = result.num_gts
        if num_gts < 1:
            return result

        gt_bboxes = gt_instances.bboxes
        gt_labels = gt_instances.labels
        gt_inds = result.gt_inds
        labels = result.labels

        selected = self._select(gt_bboxes, gt_labels)
        if not bool(selected.any()):
            return result

        pred_bboxes = pred_instances.bboxes
        num_queries = pred_bboxes.size(0)
        budget = max(1, int(self.max_extra_ratio * num_queries))
        iou_pg = bbox_overlaps(pred_bboxes, gt_bboxes)  # [Q, G]

        added = 0
        for g in torch.nonzero(selected, as_tuple=False).flatten().tolist():
            if added >= budget:
                break
            have = int((gt_inds == g + 1).sum())
            need = 1 + self.extra_pos - have
            if need <= 0:
                continue
            for _ in range(need):
                free = torch.nonzero(gt_inds == 0, as_tuple=False).flatten()
                if free.numel() == 0:
                    break
                cand_iou = iou_pg[free, g]
                ok = cand_iou >= self.min_pred_iou
                if not bool(ok.any()):
                    break
                pick = free[torch.argmax(cand_iou)]
                gt_inds[pick] = g + 1
                labels[pick] = gt_labels[g]
                added += 1
            self._stat_selected += 1

        self._stat_extra += added
        result.gt_inds = gt_inds
        result.labels = labels
        return result
