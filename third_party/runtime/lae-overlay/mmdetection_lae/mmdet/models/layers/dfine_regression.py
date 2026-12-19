"""D-FINE style distribution regression for LAE-DINO (B1 prototype).

This module keeps the existing head interface: the regression branch still
returns a 4-D ``cxcywh`` delta, but the delta is the expectation of a discrete
distribution over ``[ -delta_range, delta_range ]`` in inverse-sigmoid space.
The raw logits are kept on the module for the FDR/DFL loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_overlaps


@MODELS.register_module()
class DFineRegBranch(nn.Module):
    """MLP that predicts 4 distributions and returns their expectation."""

    def __init__(self,
                 embed_dims: int = 256,
                 reg_max: int = 32,
                 delta_range: float = 4.0,
                 hidden_dims: int = 256) -> None:
        super().__init__()
        if embed_dims <= 0 or reg_max < 1 or delta_range <= 0:
            raise ValueError('invalid DFineRegBranch dimensions')
        self.embed_dims = int(embed_dims)
        self.reg_max = int(reg_max)
        self.delta_range = float(delta_range)
        self.fc1 = nn.Linear(self.embed_dims, int(hidden_dims))
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(int(hidden_dims), 4 * (self.reg_max + 1))
        bins = torch.linspace(-self.delta_range, self.delta_range,
                              self.reg_max + 1)
        self.register_buffer('bins', bins, persistent=False)
        self.last_logits = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.fc2.weight)
        # Start from a sharp peak at delta=0.  A uniform distribution has the
        # same expectation but a much weaker/less localized DFL gradient.
        bias = torch.zeros(4 * (self.reg_max + 1))
        center = self.reg_max // 2
        for coord in range(4):
            bias[coord * (self.reg_max + 1) + center] = 5.0
        with torch.no_grad():
            self.fc2.bias.copy_(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.fc2(self.act(self.fc1(x)))
        logits = logits.view(*x.shape[:-1], 4, self.reg_max + 1)
        # Keep the graph: the FDR loss is applied after the forward pass.
        self.last_logits = logits
        probs = logits.softmax(dim=-1)
        return (probs * self.bins.to(logits)).sum(dim=-1)


def dfine_dfl_loss(logits: torch.Tensor,
                   target_boxes: torch.Tensor,
                   weights: torch.Tensor,
                   pred_boxes: torch.Tensor,
                   reference: torch.Tensor,
                   reg_max: int,
                   delta_range: float,
                   iou_gamma: float = 2.0,
                   base_delta: torch.Tensor = None) -> torch.Tensor:
    """Distribution focal loss on the inverse-sigmoid box delta.

    Args:
        logits: ``[B, Q, 4, reg_max + 1]`` raw distribution logits.
        target_boxes: ``[B*Q, 4]`` normalized GT ``cxcywh``.
        weights: ``[B*Q]`` matched-query weights (0/1).
        pred_boxes: ``[B*Q, 4]`` decoded predicted boxes (for IoU weighting).
        reference: ``[B, Q, 4]`` inverse-sigmoid reference boxes.
        reg_max: number of bins minus one.
        delta_range: distribution support is ``[-delta_range, delta_range]``.
        iou_gamma: exponent for the IoU weighting.
    """
    bsz, num_queries, _, num_bins = logits.shape
    if num_bins != reg_max + 1:
        raise ValueError('logits last dim must be reg_max + 1')
    target = target_boxes.reshape(bsz, num_queries, 4).to(logits.dtype)
    target = target.clamp(1e-6, 1.0 - 1e-6)
    target_logit = torch.log(target) - torch.log1p(-target)
    target_delta = target_logit - reference.detach().to(logits.dtype)
    if base_delta is not None:
        target_delta = target_delta - base_delta.reshape(
            bsz, num_queries, 4).to(logits.dtype)
    target_delta = target_delta.clamp(-delta_range, delta_range)

    position = (target_delta + delta_range) / (2.0 * delta_range)
    position = position * (num_bins - 1)
    lower = position.floor().long().clamp(0, num_bins - 1)
    upper = position.ceil().long().clamp(0, num_bins - 1)
    frac = (position - lower.to(position.dtype)).clamp(0.0, 1.0)

    log_probs = F.log_softmax(logits, dim=-1)
    loss = -(1.0 - frac) * log_probs.gather(
        -1, lower.unsqueeze(-1)).squeeze(-1) - frac * log_probs.gather(
            -1, upper.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        pred = pred_boxes.reshape(bsz, num_queries, 4).to(logits.dtype)
        iou = bbox_overlaps(
            bbox_cxcywh_to_xyxy(pred),
            bbox_cxcywh_to_xyxy(target),
            is_aligned=True).clamp(0.0, 1.0)
        if weights.numel() == bsz * num_queries:
            weight = weights.reshape(bsz, num_queries)
        else:
            weight = weights.reshape(bsz * num_queries, -1).mean(-1).reshape(
                bsz, num_queries)
        weight = weight.to(logits.dtype) * iou.pow(iou_gamma)
    weight = weight.unsqueeze(-1)
    denom = weight.sum() * 4.0 + 1e-6
    return (loss * weight).sum() / denom
