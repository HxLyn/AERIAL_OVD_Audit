"""Fixed Haar detail evidence and bounded encoder proposal reranking."""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def haar_detail_energy(shallow: Tensor) -> Tensor:
    """Return stride-8 Haar detail energy from a stride-4 feature map."""
    if shallow.ndim != 4:
        raise ValueError('shallow features must have shape [B, C, H, W]')
    _, _, height, width = shallow.shape
    x = F.pad(shallow.float(), (0, width % 2, 0, height % 2),
              mode='replicate')
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    lh = (a - b + c - d) * 0.5
    hl = (a + b - c - d) * 0.5
    hh = (a - b - c + d) * 0.5
    return (lh.square() + hl.square() + hh.square() + 1e-6).sqrt().mean(
        dim=1, keepdim=True)


def normalize_hf_evidence(energy: Tensor,
                          valid_mask: Optional[Tensor] = None) -> Tensor:
    """Robustly map each image's valid detail energy to [0, 1]."""
    if energy.ndim != 4 or energy.shape[1] != 1:
        raise ValueError('energy must have shape [B, 1, H, W]')
    values = torch.log1p(energy.float().clamp_min(0))
    if valid_mask is None:
        valid_mask = torch.ones_like(values, dtype=torch.bool)
    elif valid_mask.ndim == 3:
        valid_mask = valid_mask.unsqueeze(1)
    if valid_mask.shape != values.shape:
        raise ValueError('valid_mask must match energy spatial dimensions')
    outputs = []
    for image, valid in zip(values, valid_mask):
        selected = image[valid]
        if selected.numel() == 0:
            outputs.append(torch.zeros_like(image))
            continue
        low = torch.quantile(selected, 0.05)
        high = torch.quantile(selected, 0.95)
        normalized = ((image - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
        outputs.append(normalized * valid.to(normalized.dtype))
    return torch.stack(outputs)


def align_hf_to_encoder(hf_map: Tensor, spatial_shapes: Tensor,
                        memory_mask: Optional[Tensor] = None) -> Tensor:
    """Resize and flatten evidence in the Encoder's exact level order."""
    if hf_map.ndim != 4 or hf_map.shape[1] != 1:
        raise ValueError('hf_map must have shape [B, 1, H, W]')
    parts = []
    for height, width in spatial_shapes.tolist():
        resized = F.interpolate(
            hf_map.float(), size=(int(height), int(width)),
            mode='bilinear', align_corners=False)
        parts.append(resized.flatten(2).squeeze(1))
    aligned = torch.cat(parts, dim=1)
    if memory_mask is not None:
        if memory_mask.shape != aligned.shape:
            raise ValueError('memory_mask must match flattened evidence')
        aligned = aligned.masked_fill(memory_mask, 0)
    return aligned


def hf_protected_topk(class_logits: Tensor,
                      hf_flat: Tensor,
                      num_queries: int,
                      candidate_valid_mask: Optional[Tensor] = None,
                      strength: float = 0.0,
                      evidence_clip: float = 0.5
                      ) -> Tuple[Tensor, Tensor, Tensor]:
    """Select a fixed query budget with a bounded, per-image HF score bias."""
    if class_logits.ndim != 3:
        raise ValueError('class_logits must have shape [B, N, C]')
    if hf_flat.shape != class_logits.shape[:2]:
        raise ValueError('hf_flat must have shape [B, N]')
    if not math.isfinite(strength) or not math.isfinite(evidence_clip) or strength < 0 or evidence_clip <= 0:
        raise ValueError('strength must be non-negative and clip positive')
    base_scores = class_logits.max(dim=-1).values
    if candidate_valid_mask is None:
        candidate_valid_mask = torch.ones_like(base_scores, dtype=torch.bool)
    if candidate_valid_mask.shape != base_scores.shape:
        raise ValueError('candidate_valid_mask must have shape [B, N]')
    valid = candidate_valid_mask & torch.isfinite(base_scores)
    if torch.any(valid.sum(dim=1) < num_queries):
        raise ValueError('valid proposal count is smaller than query budget')
    if strength == 0:
        ranking_scores = base_scores.masked_fill(~valid, -torch.inf)
        return ranking_scores.topk(num_queries, dim=1).indices, base_scores, ranking_scores

    scores = base_scores.float().masked_fill(~valid, 0)
    weights = valid.to(scores.dtype)
    count = weights.sum(dim=1, keepdim=True).clamp_min(1)
    mean = (scores.masked_fill(~valid, 0) * weights).sum(
        dim=1, keepdim=True) / count
    variance = (((scores - mean).square()) * weights).sum(
        dim=1, keepdim=True) / count
    score_std = variance.sqrt().clamp_min(0.05).detach()
    if not torch.isfinite(hf_flat[valid]).all():
        raise ValueError('non-finite evidence on valid proposals')
    evidence = hf_flat.float().masked_fill(~valid, 0)
    evidence_mean = (evidence * weights).sum(dim=1, keepdim=True) / count
    centered_evidence = (evidence - evidence_mean).clamp(
        -evidence_clip, evidence_clip)
    ranking_scores = scores + float(strength) * score_std * centered_evidence
    ranking_scores = ranking_scores.masked_fill(~valid, -torch.inf)
    indices = ranking_scores.topk(num_queries, dim=1).indices
    return indices, base_scores, ranking_scores


EVIDENCE_MODES = ('haar', 'sobel', 'll', 'shuffle', 'level_prior')


def fixed_evidence_energy(shallow: Tensor, mode: str) -> Tensor:
    """Channel-wise fixed filters; all maps have ceil(H/2),ceil(W/2)."""
    if mode not in EVIDENCE_MODES:
        raise ValueError(f'Unknown HFPM evidence mode: {mode}')
    if mode in ('haar', 'shuffle'):
        return haar_detail_energy(shallow)
    x = shallow.float()
    h, w = x.shape[-2:]
    if mode == 'level_prior':
        return x.new_zeros((x.shape[0], 1, (h + 1) // 2, (w + 1) // 2))
    if mode == 'll':
        x = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
        ll = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] +
              x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) * .5
        return ll.abs().mean(1, keepdim=True)
    # Sobel on every channel, then energy aggregation; no channel cancellation.
    kernel = x.new_tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]]) / 4
    channels = x.shape[1]
    padded = F.pad(x, (1, 1, 1, 1), mode='replicate')
    dx = F.conv2d(padded, kernel[None, None].repeat(channels, 1, 1, 1),
                  groups=channels)
    dy = F.conv2d(padded, kernel.t()[None, None].repeat(channels, 1, 1, 1),
                  groups=channels)
    energy = (dx.square() + dy.square() + 1e-6).sqrt().mean(1, keepdim=True)
    energy = F.pad(energy, (0, w % 2, 0, h % 2), mode='replicate')
    return F.avg_pool2d(energy, 2, 2)


def shuffle_evidence(hf_map, valid_mask, image_ids, seed=123456):
    """Shuffle valid pixels only; independent of rank, batching and global RNG."""
    if len(image_ids) != hf_map.shape[0] or valid_mask.shape != hf_map.shape:
        raise ValueError('shuffle requires matching masks and image IDs')
    result = hf_map.clone()
    for i, image_id in enumerate(image_ids):
        generator = torch.Generator(device='cpu')
        generator.manual_seed((int(seed) + int(image_id) * 1000003) % (2**63 - 1))
        values = hf_map[i][valid_mask[i]]
        order = torch.randperm(values.numel(), generator=generator).to(values.device)
        result[i][valid_mask[i]] = values[order]
        result[i].masked_fill_(~valid_mask[i], 0)
    return result


def level_prior_evidence(hf_map, spatial_shapes, memory_mask, priors=(1., .5, .25, 0.)):
    if len(priors) != len(spatial_shapes):
        raise ValueError('one prior required per encoder level')
    parts = [hf_map.new_full((hf_map.shape[0], int(h) * int(w)), float(p))
             for (h, w), p in zip(spatial_shapes.tolist(), priors)]
    result = torch.cat(parts, 1)
    return result if memory_mask is None else result.masked_fill(memory_mask, 0)


def proposal_set_diagnostics(ious, stages, native_indices, selected_indices,
                             input_areas, original_areas, thresholds=(.5, .75, .85)):
    """IoUs are candidate x GT; counts allow candidate reuse, not COCO AR."""
    if ious.ndim != 2 or input_areas.ndim != 1 or original_areas.ndim != 1:
        raise ValueError('expected candidate x GT IoUs and one-dimensional areas')
    if ious.shape[1] != input_areas.numel() or ious.shape[1] != original_areas.numel():
        raise ValueError('GT areas must match the IoU matrix')

    def candidate_ids(indices, name):
        indices = torch.as_tensor(indices, device=ious.device, dtype=torch.long)
        if indices.ndim != 1:
            raise ValueError(f'{name} indices must be one-dimensional')
        if indices.numel() and (indices.min() < 0 or indices.max() >= ious.shape[0]):
            raise ValueError(f'{name} indices are outside the candidate set')
        return torch.unique(indices)

    stage_ids = {name: candidate_ids(indices, name)
                 for name, indices in stages.items()}
    native_ids = candidate_ids(native_indices, 'native')
    selected_ids = candidate_ids(selected_indices, 'selected')
    if native_ids.numel() != selected_ids.numel():
        raise ValueError('native and selected query sets must have equal budgets')

    def best_iou(indices):
        if ious.shape[1] == 0:
            return ious.new_zeros((0,))
        if indices.numel() == 0:
            return ious.new_zeros((ious.shape[1],))
        return ious[indices].amax(0)

    best = {name: best_iou(indices) for name, indices in stage_ids.items()}
    best['native'] = best_iou(native_ids)
    best['selected'] = best_iou(selected_ids)
    added_ids = selected_ids[~torch.isin(selected_ids, native_ids)]
    removed_ids = native_ids[~torch.isin(native_ids, selected_ids)]
    result = dict(selected_count=int(selected_indices.numel()),
                  replaced=int(added_ids.numel()),
                  positional_changes=int((torch.as_tensor(
                      selected_indices, device=ious.device) != torch.as_tensor(
                          native_indices, device=ious.device)).sum()),
                  replacement_quality={}, coverage={})
    for threshold in thresholds:
        threshold = float(threshold)
        if not 0 <= threshold <= 1:
            raise ValueError('IoU thresholds must be in [0, 1]')
        added_best = best_iou(added_ids)
        removed_best = best_iou(removed_ids)
        result['replacement_quality'][f'{threshold:.2f}'] = dict(
            added=int(added_ids.numel()),
            added_foreground=int((added_best >= threshold).sum()),
            removed=int(removed_ids.numel()),
            removed_foreground=int((removed_best >= threshold).sum()))
    for coordinate, areas in [('input', input_areas), ('original', original_areas)]:
        groups = dict(all=torch.ones_like(areas, dtype=torch.bool), small=areas <= 1024,
                      medium=(areas > 1024) & (areas <= 9216), large=areas > 9216)
        result['coverage'][coordinate] = {}
        for threshold in thresholds:
            rows = {}
            for group, mask in groups.items():
                hits = {key: values[mask] >= threshold for key, values in best.items()}
                rescued = int((hits['selected'] & ~hits['native']).sum())
                lost = int((hits['native'] & ~hits['selected']).sum())
                rows[group] = dict(gt=int(mask.sum()),
                    covered={key: int(value.sum()) for key, value in hits.items()},
                    rescue=rescued, lost=lost, net_rescue=rescued-lost)
            result['coverage'][coordinate][f'{threshold:.2f}'] = rows
    return result
