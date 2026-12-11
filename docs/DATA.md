# Data and model sources

This release does not redistribute benchmark images or model weights.

| Resource | Source | Notes |
|---|---|---|
| DIOR | Li et al., ISPRS JPRS 2020 | 800×800 optical remote-sensing images; published GSD range 0.5–30 m |
| DOTAv2 | Ding et al., TPAMI 2022 | large aerial images; published GSD range 0.1–4.5 m |
| FAIR1M | Sun et al., ISPRS JPRS 2022 | Gaofen/Google Earth; published GSD range 0.3–0.8 m |
| VisDrone | Zhu et al., TPAMI 2022 | drone imagery; altitude 20–200 m; GSD platform-dependent |
| LAE-1M / LAE-DINO | Pan et al., AAAI 2025 | corpus and checkpoint from the original release |

The COCO-format splits used here do not distribute per-image GSD. The GSD values
above are published dataset-level ranges, not per-image metadata.

## Dump provenance

`metadata/DUMP_REGISTRY.csv` records the checkpoint, split, geometry, fill,
maxDets, prediction cap, status, checkpoint SHA-256, prompt mode, and split file
for every reported AP. See `docs/DUMPS.md` for the dump distribution plan.
