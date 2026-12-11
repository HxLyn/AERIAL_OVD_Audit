# Configs

`fair_zs_lae1m_800.template.py` is the reference recipe for the true LAE-1M
zero-shot FAIR1M dump. Render it with `scripts/render_config.py` after setting
the three environment variables; the generated `fair_zs_lae1m_800.py` is
git-ignored. It inherits a generated zero-shot base config from the LAE-DINO
project:

```
$AERIAL_OVD_ROOT/zs_visdrone_20261122_val/t800/20261123_020044/vis_data/config.py
```

That base config contains the LAE-DINO model definition and the LAE-1M
training metadata; it is not redistributed here. If you reproduce the run,
generate/point to the equivalent zero-shot base config in your checkout and set
`AERIAL_OVD_BASE_CONFIG`.

Key settings:

- checkpoint: `lae_dino_swint_lae1m-28ca3a15.pth`
- model vocabulary size: 1600 (LAE-1M)
- FAIR1M query classes: 37, class names verbatim, no prompt template
- test short side: 800; long-side cap: 1333
- COCO maxDets: 100; detector prediction cap: 300
- one deterministic evaluation
