"""Pairwise (RankNet) ranking loss over queries matched to the same object.

Why this exists
---------------
The diagnosis says the headroom on DIOR is in *ranking*: a perfect reordering of
the existing boxes by their true IoU is worth +9.04 AP, while a perfect class
assignment is worth only +0.51.  The IoU-aware classification target (tau) puts
the IoU into the *value* of a pointwise target and captures +0.50 AP of that
+9.04.  The remaining gap is not a tuning problem: a pointwise target cannot
express "query A should score above query B", because the loss sees each query
in isolation.

This loss supplies exactly that missing relation.  For every ground-truth object,
the queries matched to it (one per decoder layer) form a ranking group; within a
group the model should order its scores the way the boxes' true IoUs are ordered.
That is a pairwise logistic (RankNet) objective, so it only ever compares queries
that refer to the same object -- it never asks the model to compare unrelated
boxes, which would be meaningless in an open-vocabulary setting.

Design notes
------------
* The loss is scale-free: it depends on score *differences*, so it is added to
  the classification loss rather than replacing it, and the normaliser of the
  classification loss is untouched.
* It never touches negatives.  Nothing here can reward suppressing a class, so
  the failure mode of "ranking loss destroys recall" is avoided by construction.
* ``temperature`` sets how hard the ordering is enforced; ``1.0`` is soft,
  ``0.05`` is nearly a hard constraint.
"""
from typing import Dict, Sequence

import torch
import torch.nn.functional as F


def pairwise_rank_loss(scores: torch.Tensor,
                       ious: torch.Tensor,
                       group_ids: torch.Tensor,
                       temperature: float = 0.1) -> torch.Tensor:
    """RankNet loss within each group.

    Args:
        scores: (N,) predicted scores of the positive queries, differentiable.
        ious: (N,) true IoU of each query's box with its matched GT box.
        group_ids: (N,) integer id of the GT object each query belongs to;
            equal ids form one ranking group.
        temperature: softness of the logistic; smaller = harder ordering.

    Returns:
        Scalar loss, averaged over informative pairs.  Zero (and still part of
        the graph) when no group has at least two members.
    """
    if scores.numel() != ious.numel() or scores.numel() != group_ids.numel():
        raise ValueError('scores, ious and group_ids must have equal length')
    if temperature <= 0:
        raise ValueError('temperature must be positive')

    loss = scores.new_zeros(())
    n_pairs = 0
    for g in torch.unique(group_ids):
        m = group_ids == g
        if int(m.sum()) < 2:
            continue
        s = scores[m]
        u = ious[m]
        better = (u[:, None] - u[None, :]) > 0      # i has the higher IoU
        if not bool(better.any()):
            continue                                 # identical IoUs: no order
        diff = s[:, None] - s[None, :]
        loss = loss + F.softplus(-diff[better] / temperature).sum()
        n_pairs += int(better.sum())

    if n_pairs == 0:
        # stay attached to the graph so callers can always backprop through it
        return scores.sum() * 0.0
    return loss / n_pairs


def group_key(image_index: int, label: int, box: Sequence[float],
              quant: float = 1e-3) -> str:
    """Stable key identifying one GT object across decoder layers.

    Matched queries carry a copy of the GT box in their regression target, so
    two queries matched to the same object share (image, label, quantised box).
    Quantising protects against negligible float differences between layers.
    """
    return '{}|{}|{:.0f},{:.0f},{:.0f},{:.0f}'.format(
        image_index, label, *[float(v) / quant for v in box])


def accumulate(store: Dict, scores: torch.Tensor, ious: torch.Tensor,
               keys: Sequence[str]) -> None:
    """Stash one decoder layer's positives for the end-of-layer loss."""
    store.setdefault('scores', []).append(scores)
    store.setdefault('ious', []).append(ious)
    store.setdefault('keys', []).extend(keys)


def finalise(store: Dict, temperature: float = 0.1) -> torch.Tensor:
    """Compute the ranking loss from everything stashed during the layers."""
    if not store.get('scores'):
        return torch.zeros(())
    scores = torch.cat(store['scores'])
    ious = torch.cat(store['ious'])
    keys = store['keys']
    if scores.numel() != len(keys):
        raise RuntimeError('rank store is inconsistent: {} scores vs {} keys'
                           .format(scores.numel(), len(keys)))
    uniq = {k: i for i, k in enumerate(sorted(set(keys)))}
    gid = torch.tensor([uniq[k] for k in keys], device=scores.device)
    return pairwise_rank_loss(scores, ious, gid, temperature)
