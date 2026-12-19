# Copyright (c) OpenMMLab. All rights reserved.
"""Sparse query-conditioned deformable sampling from three P2 regions."""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmdet.registry import MODELS


@MODELS.register_module()
class P2DeformableRingRefiner(nn.Module):
    """Sample a fixed set of learnable points in object/near/far regions.

    This is a lightweight deformable-attention variant: each selected query
    predicts bounded offsets and attention weights for a fixed geometric point
    set, one fused ``grid_sample`` reads all points, and scale-conditioned
    weights combine object/near/far summaries. It avoids ROI-size-dependent
    sampling and repeated full-map value projections.
    """

    # Offsets are measured in units of the proposal's full width/height.
    _BASE_POINTS = (
        (-0.25, -0.25), (0.25, -0.25),
        (-0.25, 0.25), (0.25, 0.25),
        (-0.75, 0.0), (0.75, 0.0),
        (0.0, -0.75), (0.0, 0.75),
        (-1.5, 0.0), (1.5, 0.0),
        (0.0, -1.5), (0.0, 1.5))
    _OFFSET_BOUNDS = (0.10, 0.10, 0.10, 0.10,
                      0.12, 0.12, 0.12, 0.12,
                      0.25, 0.25, 0.25, 0.25)

    def __init__(self,
                 source_channels: int = 96,
                 embed_dims: int = 256,
                 context_dims: int = 64,
                 hidden_dims: int = 128,
                 near_scale: float = 2.0,
                 far_scale: float = 4.0,
                 max_delta: float = 0.05) -> None:
        super().__init__()
        if min(source_channels, embed_dims, context_dims, hidden_dims) <= 0:
            raise ValueError('channel dimensions must be positive')
        if near_scale <= 1.0 or far_scale <= near_scale:
            raise ValueError('require 1 < near_scale < far_scale')
        if max_delta <= 0:
            raise ValueError('max_delta must be positive')

        self.source_channels = int(source_channels)
        self.embed_dims = int(embed_dims)
        self.context_dims = int(context_dims)
        self.hidden_dims = int(hidden_dims)
        self.near_scale = float(near_scale)
        self.far_scale = float(far_scale)
        self.max_delta = float(max_delta)

        self.input_proj = nn.Conv2d(source_channels, context_dims, 1)
        self.offset_head = nn.Linear(embed_dims, len(self._BASE_POINTS) * 2)
        self.point_weight_head = nn.Linear(embed_dims, len(self._BASE_POINTS))
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.point_weight_head.weight)
        nn.init.zeros_(self.point_weight_head.bias)
        self.query_norm = nn.LayerNorm(embed_dims)
        self.scale_gate = nn.Sequential(
            nn.Linear(embed_dims + 1, hidden_dims),
            nn.GELU(),
            nn.Linear(hidden_dims, 3))
        self.context_proj = nn.Sequential(
            nn.LayerNorm(context_dims),
            nn.Linear(context_dims, hidden_dims),
            nn.GELU())
        self.residual_proj = nn.Linear(hidden_dims, embed_dims)
        # A zero scalar preserves the checkpoint exactly, while allowing the
        # scalar itself to receive a useful first-step gradient.
        self.residual_gate = nn.Parameter(torch.zeros(()))
        self._last_stats = None

    @staticmethod
    def _cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
        half = boxes[..., 2:] * 0.5
        return torch.cat((boxes[..., :2] - half,
                          boxes[..., :2] + half), dim=-1)

    def _sample_points(self, feature: Tensor, points: Tensor) -> Tensor:
        """Return [B,Q,K,C] samples with one batched bilinear operation."""
        grid = points.mul(2.0).sub(1.0)
        sampled = F.grid_sample(
            feature, grid, mode='bilinear', padding_mode='zeros',
            align_corners=False)
        return sampled.permute(0, 2, 3, 1).contiguous()

    def forward(self,
                query: Tensor,
                source: Tensor,
                reference_points: Tensor,
                matching_query_count: int,
                gate_features: Optional[Tensor] = None) -> Tensor:
        if query.ndim != 3 or source.ndim != 4 or reference_points.ndim != 3:
            raise ValueError('query/source/reference_points have invalid rank')
        if (query.shape[0] != source.shape[0] or
                query.shape[0] != reference_points.shape[0]):
            raise ValueError('query, source, and boxes batch sizes must match')
        if (query.shape[-1] != self.embed_dims or
                source.shape[1] != self.source_channels):
            raise ValueError('query or source channel dimension is invalid')
        if (reference_points.shape[-1] != 4 or
                reference_points.shape[1] != query.shape[1]):
            raise ValueError('reference_points must be cxcywh for all queries')
        count = int(matching_query_count)
        if count <= 0 or count > query.shape[1]:
            raise ValueError('matching_query_count is out of range')

        start = query.shape[1] - count
        selected_query = query[:, start:].float()
        if gate_features is None:
            gate_features = query
        if gate_features.shape != query.shape:
            raise ValueError('gate_features must match the full query shape')
        gate_features = gate_features[:, start:].float()

        boxes = reference_points[:, start:].detach().float()
        center = boxes[..., :2]
        size = boxes[..., 2:].clamp_min(1e-5)
        base_points = boxes.new_tensor(self._BASE_POINTS)
        base_points = (center.unsqueeze(2) +
                       base_points.view(1, 1, -1, 2) * size.unsqueeze(2))
        offset_bounds = boxes.new_tensor(self._OFFSET_BOUNDS).view(1, 1, -1, 1)
        offsets = self.offset_head(self.query_norm(selected_query)).view(
            boxes.shape[0], count, -1, 2).tanh()
        points = base_points + offsets * offset_bounds * size.unsqueeze(2)
        points = points.clamp(0.0, 1.0)

        projected = self.input_proj(source)
        point_values = self._sample_points(
            projected, points.to(dtype=projected.dtype))
        point_logits = self.point_weight_head(
            self.query_norm(selected_query)).view(boxes.shape[0], count, 3, 4)
        point_weights = point_logits.softmax(dim=-1)
        regional_values = (point_values.view(
            boxes.shape[0], count, 3, 4, self.context_dims) *
            point_weights[..., None]).sum(dim=3)

        # The point sets are placed directly inside their respective regions;
        # no outer-minus-inner feature subtraction is needed.
        regions = regional_values

        log_area = torch.log(size.prod(dim=-1).clamp_min(1e-8))
        gate_input = torch.cat((
            self.query_norm(gate_features), log_area[..., None]), dim=-1)
        region_weights = self.scale_gate(gate_input).softmax(dim=-1)
        context = (regions * region_weights[..., None]).sum(dim=2)
        residual = self.residual_proj(self.context_proj(context)).tanh()
        scalar_gate = self.max_delta * self.residual_gate.tanh()
        delta = scalar_gate * residual

        output = query.clone()
        output[:, start:] = query[:, start:] + delta.to(query.dtype)
        self._last_stats = dict(
            mean_delta_norm=delta.detach().float().norm(dim=-1).mean(),
            mean_object_weight=region_weights[..., 0].detach().mean(),
            mean_near_weight=region_weights[..., 1].detach().mean(),
            mean_far_weight=region_weights[..., 2].detach().mean(),
            scalar_gate=scalar_gate.detach().float())
        return output
