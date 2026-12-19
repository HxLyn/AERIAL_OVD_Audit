# Copyright (c) OpenMMLab. All rights reserved.
"""Scale-conditioned P2 object and annular context for DINO queries."""

from typing import Optional

import torch
from mmcv.ops import RoIAlign
from torch import Tensor, nn

from mmdet.registry import MODELS


@MODELS.register_module()
class P2ScaleRingRefiner(nn.Module):
    """Refine selected queries using P2 object, near-ring, and far-ring values.

    The three non-overlapping regions are pooled from a projected Swin C2
    feature map. A gate conditioned only on the current query and proposal size
    selects their relative contributions. The final projection is zero
    initialized, so enabling the module initially preserves native predictions.
    """

    def __init__(self,
                 source_channels: int = 96,
                 embed_dims: int = 256,
                 hidden_dims: int = 128,
                 near_scale: float = 2.0,
                 far_scale: float = 4.0,
                 max_delta: float = 0.25,
                 sampling_ratio: int = 2,
                 roi_output_size: int = 1) -> None:
        super().__init__()
        if source_channels <= 0 or embed_dims <= 0 or hidden_dims <= 0:
            raise ValueError('channel dimensions must be positive')
        if near_scale <= 1.0 or far_scale <= near_scale:
            raise ValueError('require 1 < near_scale < far_scale')
        if max_delta <= 0 or sampling_ratio <= 0 or roi_output_size <= 0:
            raise ValueError(
                'max_delta, sampling_ratio, and roi_output_size must be positive')

        self.source_channels = int(source_channels)
        self.embed_dims = int(embed_dims)
        self.hidden_dims = int(hidden_dims)
        self.near_scale = float(near_scale)
        self.far_scale = float(far_scale)
        self.max_delta = float(max_delta)
        self.sampling_ratio = int(sampling_ratio)

        self.input_proj = nn.Conv2d(source_channels, embed_dims, kernel_size=1)
        self.roi_align = RoIAlign(
            output_size=roi_output_size,
            spatial_scale=1.0,
            sampling_ratio=self.sampling_ratio,
            pool_mode='avg',
            aligned=True)
        self.query_norm = nn.LayerNorm(embed_dims)
        self.scale_gate = nn.Sequential(
            nn.Linear(embed_dims + 1, hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, 3))
        self.context_proj = nn.Sequential(
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, hidden_dims),
            nn.GELU())
        self.residual_proj = nn.Linear(hidden_dims, embed_dims)
        nn.init.constant_(self.residual_proj.weight, 0.0)
        nn.init.constant_(self.residual_proj.bias, 0.0)
        self._last_stats = None

    @staticmethod
    def _expand(boxes: Tensor, scale: float) -> Tensor:
        center = (boxes[..., :2] + boxes[..., 2:]) * 0.5
        size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1e-5) * scale
        return torch.cat((center - size * 0.5, center + size * 0.5), dim=-1)

    @staticmethod
    def _area(boxes: Tensor) -> Tensor:
        return ((boxes[..., 2] - boxes[..., 0]).clamp_min(0) *
                (boxes[..., 3] - boxes[..., 1]).clamp_min(0))

    @staticmethod
    def _rois(boxes: Tensor, height: int, width: int) -> Tensor:
        scaled = boxes * boxes.new_tensor([width, height, width, height])
        batch_ids = torch.arange(
            boxes.shape[0], device=boxes.device).view(-1, 1).expand(
                -1, boxes.shape[1]).reshape(-1, 1).to(boxes.dtype)
        return torch.cat((batch_ids, scaled.reshape(-1, 4)), dim=1)

    def _pool(self, feature: Tensor, boxes: Tensor) -> Tensor:
        height, width = feature.shape[-2:]
        rois = self._rois(boxes, height, width).to(dtype=feature.dtype)
        values = self.roi_align(feature, rois)
        return values.flatten(2).mean(-1).reshape(
            boxes.shape[0], boxes.shape[1], self.embed_dims)

    @staticmethod
    def _annulus_from_pools(inner_mean: Tensor, outer_mean: Tensor,
                            inner_area: Tensor,
                            outer_area: Tensor) -> Tensor:
        """Recover annulus mean from its inner and enclosing RoI means."""
        ring_area = (outer_area - inner_area).clamp_min(1e-6)
        ring = (outer_mean * outer_area[..., None] -
                inner_mean * inner_area[..., None]) / ring_area[..., None]
        empty = outer_area <= inner_area
        return torch.where(empty[..., None], torch.zeros_like(ring), ring)

    def forward(self,
                query: Tensor,
                source: Tensor,
                reference_points: Tensor,
                matching_query_count: int,
                gate_features: Optional[Tensor] = None) -> Tensor:
        if query.ndim != 3 or source.ndim != 4 or reference_points.ndim != 3:
            raise ValueError('query/source/reference_points have invalid rank')
        if query.shape[0] != source.shape[0] or query.shape[0] != reference_points.shape[0]:
            raise ValueError('query, source, and box batch sizes must match')
        if query.shape[-1] != self.embed_dims or source.shape[1] != self.source_channels:
            raise ValueError('query or source channel dimension is invalid')
        if reference_points.shape[-1] != 4 or reference_points.shape[1] != query.shape[1]:
            raise ValueError('reference_points must be cxcywh for every query')
        count = int(matching_query_count)
        if count <= 0 or count > query.shape[1]:
            raise ValueError('matching_query_count is out of range')

        start = query.shape[1] - count
        selected_query = query[:, start:]
        if gate_features is None:
            gate_features = query
        if gate_features.shape != query.shape:
            raise ValueError('gate_features must match the full query tensor shape')
        gate_features = gate_features[:, start:].float()
        boxes = reference_points[:, start:].detach()
        center, size = boxes[..., :2], boxes[..., 2:].clamp_min(1e-5)
        inner = torch.cat((center - size * 0.5, center + size * 0.5), -1)
        near = self._expand(inner, self.near_scale).clamp(0.0, 1.0)
        far = self._expand(inner, self.far_scale).clamp(0.0, 1.0)
        inner = inner.clamp(0.0, 1.0)

        feature = self.input_proj(source)
        pooled_boxes = torch.cat((inner, near, far), dim=1)
        pooled_values = self._pool(feature, pooled_boxes)
        object_value, near_mean, far_mean = pooled_values.split(count, dim=1)
        inner_area = self._area(inner)
        near_area = self._area(near)
        far_area = self._area(far)
        near_value = self._annulus_from_pools(
            object_value, near_mean, inner_area, near_area)
        far_value = self._annulus_from_pools(
            near_mean, far_mean, near_area, far_area)

        log_area = torch.log(size.prod(dim=-1).clamp_min(1e-8))
        gate_input = torch.cat((
            self.query_norm(gate_features), log_area[..., None]), dim=-1)
        weights = self.scale_gate(gate_input).softmax(dim=-1)
        context = (weights[..., 0:1] * object_value.float() +
                   weights[..., 1:2] * near_value.float() +
                   weights[..., 2:3] * far_value.float())
        residual = self.residual_proj(self.context_proj(context)).tanh()
        delta = self.max_delta * residual

        output = query.clone()
        output[:, start:] = selected_query + delta.to(query.dtype)
        self._last_stats = dict(
            mean_delta_norm=delta.detach().norm(dim=-1).mean(),
            mean_object_weight=weights[..., 0].detach().mean(),
            mean_near_weight=weights[..., 1].detach().mean(),
            mean_far_weight=weights[..., 2].detach().mean())
        return output
