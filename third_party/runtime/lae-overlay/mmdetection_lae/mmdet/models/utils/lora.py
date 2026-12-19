"""Low-rank adaptation used as a *capacity probe*.

The probe is not a method we claim: it exists to answer one question with a
matched control -- if we inject a fixed amount of extra capacity, does placing it
at the finest feature level (stride 8, where small objects live) move AP_s any
more than placing it at a coarse level (stride 32)?

``lora_B`` is initialised to zero, so an injected layer is bit-identical to the
un-injected model at step 0 and the probe does not perturb the starting point.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """``base`` plus a rank-``rank`` update, scaled by ``alpha / rank``."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(
            torch.zeros(rank, base.in_features,
                        device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank,
                        device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):  # noqa: D102
        out = self.base(x)
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        return out + self.scale * delta

    def extra_repr(self) -> str:
        return (f'in={self.base.in_features}, out={self.base.out_features}, '
                f'rank={self.rank}, scale={self.scale:.2f}')


def adapter_params(model) -> int:
    """Number of injected adapter parameters currently in ``model``."""
    return sum(p.numel() for n, p in model.named_parameters()
               if '.lora_A' in n or '.lora_B' in n)


def inject_lora(model, stage_indices, rank=8, alpha=16.0,
                targets=('qkv', 'proj', '0', '1')):
    """Replace Linear layers inside ``stages.<i>`` with :class:`LoRALinear`.

    Parameters
    ----------
    model : nn.Module
        Must expose a ``stages`` ModuleList, as mmdet's SwinTransformer does.
    stage_indices : sequence of int
        Which stages to adapt, e.g. ``(0,)`` for stride 8 or ``(2,)`` for stride 32.
    targets : sequence of str
        Leaf module names to adapt.  Swin blocks use ``attn.w_msa.qkv``,
        ``attn.w_msa.proj``, ``ffn.layers.0.0`` and ``ffn.layers.1``; the last two
        leaves are both named ``0`` and ``1`` so both are matched.
    """
    patched = []
    for name, child in list(model.named_modules()):
        parts = name.split('.')
        if len(parts) < 3 or parts[0] != 'stages':
            continue
        try:
            if int(parts[1]) not in set(stage_indices):
                continue
        except ValueError:
            continue
        if parts[-1] not in targets or not isinstance(child, nn.Linear):
            continue
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(child, rank=rank, alpha=alpha))
        patched.append(name)
    return patched
