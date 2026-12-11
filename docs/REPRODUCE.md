# Reproduction guide

All paths below are relative to this release. `DATA_ROOT` is the directory that
contains the public benchmarks (`DIOR/`, `DOTAv2/`, `FAIR1M/`, `VisDrone/`), and
`DUMPS` is the directory containing the prediction dumps.

## 1. Dump-based AP (no GPU)

```bash
python code/tools/perclass_ap.py \
  --ann $DATA_ROOT/DIOR/DIOR_val.json \
  --pkl $DUMPS/fill_20261207/lae1m_zs_dior_d05_gray.pkl \
  --out /tmp/aerial_ovd_eval --tag _zs_gray
```

`perclass_ap.py` uses the official `pycocotools.cocoeval.COCOeval` and prints
per-class AP and the class mean. For DIOR base/novel splits, add
`--splits metadata/supaf_splits_20261118.json`.

## 2. Fill control (Table 2 / supplement Table S2)

Evaluate the `_d05` gray, black, and mirrored dumps for the four detectors.
The gray baseline must be the `pad_gray_d05` geometry, not the original
`d=1.0` images.

Expected gray / black / mirrored AP:

| Detector | Gray | Black | Mirrored |
|---|---:|---:|---:|
| LAE-1M ZS | 63.44 | 62.64 | 31.70 |
| LAE-1M L-ft | 65.33 | 64.48 | 35.25 |
| GDINO-init | 25.10 | 25.23 | 10.67 |
| Faster R-CNN | 46.11 | 45.12 | 21.90 |

Black − gray: −0.80 / −0.85 / +0.13 / −0.99 AP.

## 3. FAIR1M true LAE-1M zero-shot

```bash
export AERIAL_OVD_ROOT=/path/to/LAE-DINO-clean
export AERIAL_OVD_DATA=$DATA_ROOT
export AERIAL_OVD_BASE_CONFIG=$AERIAL_OVD_ROOT/zs_visdrone_20261122_val/t800/20261123_020044/vis_data/config.py
bash scripts/run_fair1m_zs.sh
```

Expected AP **34.39** (34.386486); dump SHA-256
`a773f1ed1487013bdcfbb09367b95ae1b03f7dd57467a99ab06b820686eb569d`.
The earlier `fair1m_ctrl_800.pkl` is an 8-epoch fine-tune and is not a
zero-shot result.

## 4. Scale matrix and Table 5

```bash
python code/tools/perclass_ap.py \
  --ann $DATA_ROOT/DOTAv2/DOTAv2_val.json \
  --pkl $DUMPS/sweep5/lae_d0_t896.pkl \
  --out /tmp/aerial_ovd_eval --tag _d0_t896
```

Expected values are in supplement Table S1 and main Table 5. The D1−D0
difference at S=1280 is 4.64 AP for the exact two-seed mean; the archived
seed-1 pair gives 5.28 AP. Seed-2 per-image dumps are not all archived.

## 5. Oracle injection

```bash
python code/tools/a4_inject_miss_miss.py \
  --gt $DATA_ROOT/DOTAv2/DOTAv2_val.json \
  --pkl $DUMPS/sweep5/lae_d1_t1152.pkl \
  --instances instances.csv \
  --score-thr 0.0 --match-thr 0.3 \
  --out /tmp/a4_miss_miss.json
```

Expected baseline 59.55 AP; only-1024 injection 60.71 (+1.17); both-missed
injection 70.76 (+11.21); no-box / low-IoU / wrong-class 67.97 / 62.09 / 60.31.

## 6. Pre-training overlap

```bash
python code/tools/check_pretrain_overlap.py --root $DATA_ROOT
```

Expected: DIOR 68.4% train / 0% val; DOTAv2 83.7% train / 0% val; FAIR1M
100% / 100%. Matching is by exact file basename and is a lower bound.

## 7. Six-field card

See `docs/SIX_FIELD_TEMPLATE.md`. A worked DIOR example is in the manuscript
Table 3.
