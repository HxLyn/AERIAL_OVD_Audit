"""Matched-query four-dimensional high-IoU box residual."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_overlaps
from mmdet.registry import MODELS
from torch import Tensor


def _safe_log(value: Tensor, minimum: float = 1e-6) -> Tensor:
    return value.clamp_min(minimum).log()


@MODELS.register_module()
class HighIoUBoxResidual(nn.Module):
    """Predict a bounded center and log-size correction for final DINO boxes.

    The module receives the final decoder query and the native normalized
    ``cxcywh`` box. It predicts:

    * normalized center offsets ``dcx, dcy``;
    * logarithmic size offsets ``dlogw, dlogh``.

    A zero-initialized output projection keeps the native detector exactly
    unchanged at initialization. ``writeback=False`` provides a parameter- and
    loss-matched no-op control for a paired screen.

    ``posthoc=True`` exposes native boxes during training and applies the
    learned residual in evaluation. This keeps native bbox/IoU losses out of
    the residual gradient while still measuring the deployed correction path.
    """

    def __init__(self,
                 embed_dims: int = 256,
                 hidden_dims: int = 128,
                 center_scale: float = 0.05,
                 size_scale: float = 0.35,
                 writeback: bool = True,
                 posthoc: bool = False,
                 min_size: float = 1e-4) -> None:
        super().__init__()
        if min(embed_dims, hidden_dims) <= 0:
            raise ValueError('embed_dims and hidden_dims must be positive')
        if center_scale <= 0 or size_scale <= 0:
            raise ValueError('residual scales must be positive')
        if min_size <= 0:
            raise ValueError('min_size must be positive')
        self.embed_dims = int(embed_dims)
        self.hidden_dims = int(hidden_dims)
        self.center_scale = float(center_scale)
        self.size_scale = float(size_scale)
        self.writeback = bool(writeback)
        self.posthoc = bool(posthoc)
        self.min_size = float(min_size)

        self.query_norm = nn.LayerNorm(self.embed_dims)
        geometry_dims = 6
        self.residual_head = nn.Sequential(
            nn.Linear(self.embed_dims + geometry_dims, self.hidden_dims),
            nn.GELU(),
            nn.Linear(self.hidden_dims, self.hidden_dims),
            nn.GELU(),
            nn.Linear(self.hidden_dims, 4))
        final = self.residual_head[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    @staticmethod
    def _geometry(boxes: Tensor) -> Tensor:
        sizes = boxes[..., 2:].clamp_min(1e-6)
        log_sizes = sizes.log()
        log_area = (sizes[..., 0] * sizes[..., 1]).clamp_min(1e-12).log()
        log_aspect = (sizes[..., 0] / sizes[..., 1]).clamp_min(1e-6).log()
        return torch.cat(
            (boxes[..., :2], log_sizes,
             log_area.unsqueeze(-1), log_aspect.unsqueeze(-1)), dim=-1)

    @property
    def writeback_enabled(self) -> bool:
        """Return whether the current phase applies the learned residual."""
        return (not self.training) if self.posthoc else self.writeback

    def forward(self, query: Tensor, boxes: Tensor) -> Tuple[Tensor, Dict]:
        if query.ndim != 3 or boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError('query/boxes must have shapes [B,Q,C]/[B,Q,4]')
        if query.shape[:2] != boxes.shape[:2]:
            raise ValueError('query and box batch/query dimensions must match')
        if query.shape[-1] != self.embed_dims:
            raise ValueError('query embedding dimension does not match config')

        boxes_fp32 = boxes.float()
        query_fp32 = query.float()
        features = torch.cat(
            (self.query_norm(query_fp32), self._geometry(boxes_fp32)), dim=-1)
        raw = self.residual_head(features)
        delta = torch.cat((
            self.center_scale * torch.tanh(raw[..., :2]),
            self.size_scale * torch.tanh(raw[..., 2:])), dim=-1)
        corrected_centers = boxes_fp32[..., :2] + delta[..., :2]
        corrected_sizes = (
            boxes_fp32[..., 2:].clamp_min(self.min_size) *
            delta[..., 2:].exp())
        corrected = torch.cat((corrected_centers, corrected_sizes), dim=-1)
        corrected = corrected.clamp(min=0.0, max=1.0)
        corrected = corrected.clamp_min(self.min_size)
        writeback = self.writeback_enabled
        output = corrected if writeback else boxes
        record = {
            'native_boxes': boxes.detach().float(),
            'corrected_boxes': corrected.detach(),
            'residual': delta,
            'delta_norm': delta.detach().norm(dim=-1),
            'writeback': writeback,
            'posthoc': self.posthoc,
        }
        return output.to(dtype=boxes.dtype), record


def matched_high_iou_residual_loss(
        residual: Tensor,
        native_boxes: Tensor,
        target_boxes: Tensor,
        bbox_weights: Tensor,
        min_weight: float = 0.25,
        focus_iou: float = 0.5,
        beta: float = 0.02,
        unmatched_weight: float = 0.0) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Supervise matched corrections and unmatched-query identity.

    ``unmatched_weight=0`` preserves the legacy positive-only objective.
    A positive value supervises unmatched queries toward zero correction,
    preventing a post-hoc head from changing arbitrary FP or duplicate boxes.
    """
    if residual.ndim != 2 or residual.shape[-1] != 4:
        raise ValueError('residual must have shape [N,4]')
    if native_boxes.shape != residual.shape or target_boxes.shape != residual.shape:
        raise ValueError('boxes/residual shapes must match')
    if bbox_weights.ndim != 2 or bbox_weights.shape[0] != residual.shape[0]:
        raise ValueError('bbox_weights must have shape [N,4]')
    if (not 0 <= min_weight <= 1 or not 0 < focus_iou <= 1 or beta <= 0 or
            not 0 <= unmatched_weight <= 1):
        raise ValueError('invalid residual-loss configuration')

    positive = bbox_weights[:, 0] > 0
    unmatched = ~positive
    zero = residual.sum() * 0.0
    if not positive.any() and unmatched_weight == 0:
        return zero, {
            'matched': residual.new_tensor(0.0),
            'unmatched': unmatched.sum().to(residual.dtype),
            'before_iou': residual.new_tensor(0.0),
            'target_delta_norm': residual.new_tensor(0.0),
            'positive_delta_norm': residual.new_tensor(0.0),
            'unmatched_delta_norm': residual[unmatched].norm(
                dim=-1).mean() if unmatched.any() else zero,
        }

    native = native_boxes.float()
    target = target_boxes.float()
    size_target = target[:, 2:].clamp_min(1e-6)
    size_native = native[:, 2:].clamp_min(1e-6)
    target_delta = torch.cat((
        target[:, :2] - native[:, :2],
        _safe_log(size_target) - _safe_log(size_native)), dim=-1)
    target_delta = torch.where(
        positive.unsqueeze(-1), target_delta, torch.zeros_like(target_delta))
    safe_target = torch.where(positive.unsqueeze(-1), target, native)
    with torch.no_grad():
        native_iou = bbox_overlaps(
            bbox_cxcywh_to_xyxy(native),
            bbox_cxcywh_to_xyxy(safe_target),
            is_aligned=True).clamp(0, 1)
        focus = (native_iou / focus_iou).clamp(0, 1)
        positive_weight = min_weight + (1.0 - min_weight) * focus

    loss_matrix = F.smooth_l1_loss(
        residual.float(), target_delta, reduction='none', beta=beta)
    query_loss = loss_matrix.mean(dim=-1)
    positive_loss = (
        (query_loss * positive_weight * positive).sum() /
        positive_weight[positive].sum().clamp_min(1.0)
        if positive.any() else zero)
    unmatched_loss = (
        query_loss[unmatched].mean()
        if unmatched.any() else zero)
    # Normalize positive and identity terms separately. A combined weighted
    # mean would let the thousands of unmatched queries overwhelm the handful
    # of matched positive queries even for a small per-query weight.
    loss = positive_loss + float(unmatched_weight) * unmatched_loss
    corrected = torch.cat((
        native[:, :2] + residual[:, :2],
        native[:, 2:].clamp_min(1e-6) * residual[:, 2:].exp()), dim=-1)
    with torch.no_grad():
        corrected_iou = bbox_overlaps(
            bbox_cxcywh_to_xyxy(corrected.detach()),
            bbox_cxcywh_to_xyxy(safe_target),
            is_aligned=True).clamp(0, 1)
    metrics = {
        'matched': positive.sum().to(residual.dtype),
        'unmatched': unmatched.sum().to(residual.dtype),
        'before_iou': (
            native_iou[positive].mean()
            if positive.any() else residual.new_tensor(0.0)),
        'after_iou': (
            corrected_iou[positive].mean()
            if positive.any() else residual.new_tensor(0.0)),
        'target_delta_norm': (
            target_delta[positive].norm(dim=-1).mean()
            if positive.any() else residual.new_tensor(0.0)),
        'positive_delta_norm': (
            residual[positive].norm(dim=-1).mean()
            if positive.any() else residual.new_tensor(0.0)),
        'unmatched_delta_norm': (
            residual[unmatched].norm(dim=-1).mean()
            if unmatched.any() else residual.new_tensor(0.0)),
    }
    return loss, metrics
