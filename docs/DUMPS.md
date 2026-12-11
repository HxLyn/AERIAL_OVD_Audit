# Prediction dumps

The prediction dumps are not stored in Git because they are large. They will be
attached to the GitHub Release (or a Zenodo record) associated with this
repository. The dump registry in `../metadata/DUMP_REGISTRY.csv` lists every
reported AP with its checkpoint identity, geometry, expected filename, and
SHA-256 where available.

## Expected files

| File | Content | Status |
|---|---|---|
| `fair1m_zs_lae1m_800.pkl` | true LAE-1M zero-shot, FAIR1M val, S=800 | verified, 15 MB |
| `fill_20261207/*_d05_{gray,black,reflect}.pkl` | DIOR fill control | verified |
| `sweep5/lae_d0_t{896,1152,1280}.pkl` | D0 scale sweep, seed 1 | partial (3/8 sides) |
| `sweep5/lae_d1_t{896,1152,1280}.pkl` | D1 scale sweep, seed 1 | partial (3/8 sides) |
| `sweep5/frcnn_high_s1_t{896,1152,1280}.pkl` | Faster R-CNN control | partial |
| `decomp32/d1_t1024.pkl` | D1 at S=1024 for oracle decomposition | verified |
| `sweep5/lae_d1_t1152.pkl` | D1 at S=1152 for oracle decomposition | verified |

The archived `fair1m_ctrl_800.pkl` is an 8-epoch FAIR1M fine-tune, not a
zero-shot result; it is kept for provenance only and is not used in the main
tables.

## Checksums

SHA-256 values are recorded in `../metadata/DUMP_REGISTRY.csv`. Missing entries
mean the dump is not yet archived; the registry is the authoritative status.
