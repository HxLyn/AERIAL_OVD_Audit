"""LAEDINO with an optional LoRA capacity probe on the backbone.

Used only for the capacity probe, never as a proposed method: the injected
adapter is initialised to zero, so with ``lora_rank == 0`` the model is exactly
the baseline (and the probe arms differ from it only by where a fixed amount of
extra capacity is placed).

Config knobs
------------
lora_rank : int
    0 disables the probe.  Rank of the low-rank update.
lora_stages : tuple of int
    Which Swin stages receive the adapter, e.g. ``(0,)`` for stride 8 or
    ``(2,)`` for stride 32.
lora_alpha : float
    LoRA scaling numerator (effective scale = alpha / rank).
lora_targets : tuple of str
    Leaf Linear names to adapt.
"""
from mmdet.registry import MODELS
from ..utils.lora import adapter_params, inject_lora
from .lae_dino import LAEDINO


@MODELS.register_module()
class LAEDINOLoRA(LAEDINO):
    """LAEDINO plus a zero-initialised low-rank adapter on chosen stages."""

    def __init__(self,
                 lora_rank: int = 0,
                 lora_stages=(0, ),
                 lora_alpha: float = 16.0,
                 lora_targets=('qkv', 'proj', '0', '1'),
                 **kwargs):
        super().__init__(**kwargs)
        self.lora_rank = int(lora_rank)
        self.lora_stages = tuple(int(s) for s in lora_stages)
        self.lora_alpha = float(lora_alpha)
        self.lora_targets = tuple(lora_targets)
        self.lora_patched = []
        if self.lora_rank > 0:
            self.lora_patched = inject_lora(
                self.backbone, self.lora_stages, rank=self.lora_rank,
                alpha=self.lora_alpha, targets=self.lora_targets)
            print(f'[LoRA probe] rank={self.lora_rank} '
                  f'stages={self.lora_stages} '
                  f'patched={len(self.lora_patched)} '
                  f'params={adapter_params(self)}')
        else:
            print('[LoRA probe] disabled (lora_rank=0)')
