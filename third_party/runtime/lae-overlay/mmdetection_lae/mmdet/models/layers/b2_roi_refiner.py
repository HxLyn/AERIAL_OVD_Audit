"""B2: stage-0 RoIAlign refinement for LAE-DINO.

The module takes the native final boxes and a stride-4 Swin stage-0 feature
map, samples a 7x7 RoI for each query, and predicts a bounded 4-D residual.
The detector is frozen; only this module is trained.  ``shuffle_rois`` is the
control: it keeps the query/box features but samples RoIs from other queries,
so any gain from the control cannot be attributed to local visual evidence.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from torchvision.ops import roi_align


@MODELS.register_module()
class B2RoIRefiner(nn.Module):
    def __init__(self,
                 hr_in_channels: int = 96,
                 embed_dims: int = 256,
                 roi_size: int = 7,
                 hidden_dims: int = 256,
                 residual_scale: float = 0.05,
                 shuffle_rois: bool = False) -> None:
        super().__init__()
        self.hr_in_channels = int(hr_in_channels)
        self.embed_dims = int(embed_dims)
        self.roi_size = int(roi_size)
        self.hidden_dims = int(hidden_dims)
        self.residual_scale = float(residual_scale)
        self.shuffle_rois = bool(shuffle_rois)

        self.hr_proj = nn.Conv2d(self.hr_in_channels, self.embed_dims, 1)
        self.hr_norm = nn.GroupNorm(32, self.embed_dims)
        self.query_proj = nn.Linear(self.embed_dims, self.hidden_dims)
        self.box_proj = nn.Linear(4, self.hidden_dims)
        self.roi_proj = nn.Linear(self.embed_dims, self.hidden_dims)
        self.fusion = nn.Sequential(
            nn.Linear(self.hidden_dims * 3, self.hidden_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.hidden_dims),
            nn.Linear(self.hidden_dims, self.hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden_dims, 4))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, query: torch.Tensor, boxes: torch.Tensor,
                hr_feature: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Refine ``boxes`` with stage-0 RoI features.

        Args:
            query: ``[B, Q, C]`` final decoder query.
            boxes: ``[B, Q, 4]`` normalized ``cxcywh``.
            hr_feature: ``[B, hr_in_channels, H/4, W/4]``.
        """
        if query.ndim != 3 or boxes.ndim != 3 or hr_feature.ndim != 4:
            raise ValueError('invalid B2 input shapes')
        bsz, num_queries, _ = boxes.shape
        height, width = hr_feature.shape[-2:]
        if hr_feature.shape[0] != bsz:
            raise ValueError('hr_feature batch does not match boxes')
        device = boxes.device

        hr = self.hr_proj(hr_feature)
        hr = self.hr_norm(hr)
        hr = F.relu(hr, inplace=True)

        xyxy = bbox_cxcywh_to_xyxy(boxes.detach().float())
        xyxy = xyxy * boxes.new_tensor([width, height, width, height])
        xyxy = xyxy.clamp(min=0.0, max=1.0)
        xyxy[..., 2:] = xyxy[..., 2:].clamp_min(1.0)

        batch_index = torch.arange(bsz, device=device).view(bsz, 1, 1)
        batch_index = batch_index.expand(-1, num_queries, -1)
        rois = torch.cat((batch_index.float(), xyxy), dim=-1).reshape(
            -1, 5)
        if self.shuffle_rois:
            rois = rois[torch.randperm(rois.shape[0], device=device)]
        roi_feat = roi_align(
            hr, rois, output_size=(self.roi_size, self.roi_size),
            spatial_scale=1.0, sampling_ratio=2, aligned=True)
        roi_feat = F.adaptive_avg_pool2d(roi_feat, (1, 1)).flatten(1)

        query_feat = self.query_proj(query.reshape(-1, query.shape[-1]))
        box_feat = self.box_proj(boxes.reshape(-1, 4))
        roi_feat = self.roi_proj(roi_feat)
        fused = self.fusion(torch.cat(
            (query_feat, box_feat, roi_feat), dim=-1))
        residual = self.residual_scale * torch.tanh(fused).reshape(
            bsz, num_queries, 4)
        refined = (boxes + residual).clamp(min=0.0, max=1.0)
        record = {
            'residual': residual.detach(),
            'delta_norm': residual.detach().norm(dim=-1),
            'shuffle_rois': self.shuffle_rois,
        }
        return refined, record
