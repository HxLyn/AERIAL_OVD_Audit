<div align="center">
<h1 align="center">AERIAL_OVD_Audit: Auditing the Evaluation Protocol of Aerial Open-Vocabulary Detection</h1>

<h4 align="center"><em>Xin He, &nbsp; Hu Lu✉, &nbsp; Hongcheng Li, &nbsp; Jie Yang</em></h4>

<p align="center">
    <em>Air Force Engineering University, Xi'an, China</em>
</p>

</div>

<p align="center">
    <a href="https://github.com/HxLyn/AERIAL_OVD_Audit/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow"></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10-blue"></a>
    <a href="https://github.com/cocodataset/cocoapi"><img src="https://img.shields.io/badge/pycocotools-2.0.7-orange"></a>
    <a href="https://github.com/HxLyn/AERIAL_OVD_Audit/pulls"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen"></a>
</p>

<p align="center">
  <a href="#news">News</a> |
  <a href="#abstract">Abstract</a> |
  <a href="#highlights">Highlights</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#evaluation">Evaluation</a> |
  <a href="#six-field-card">Six-Field Card</a> |
  <a href="#reproduction">Reproduction</a> |
  <a href="#todo">TODO</a>
</p>

## News

- [2026/12/11] Release the dump-based evaluation toolkit: COCO AP and per-class AP, oracle injection and candidate accounting, pre-training overlap audit, resampling-config generator, crop control, and the six-field reporting card template. **Training code and prediction dumps are not part of this release.**
- [2026/12/11] Release the figure scripts for the protocol figures (no model required).

## Abstract

Aerial open-vocabulary detection (OVD) is the perception front end of language-guided UAV flight, emergency response and wide-area inspection, and it must hold across altitudes that change object scale continuously; yet its accuracy is reported as one aggregate COCO average precision (AP) at a nominal input side, which hides the resampling geometry, pre-training overlap and truncation behind the number. We introduce a six-field reporting card for initialization, training band and pre-training overlap, effective object size, coverage and fill, input geometry, the evaluation caps and the number of runs; we formalize the resize-and-pad transform, link it to ground sampling distance, and probe them with size-matched and fixed-geometry controls, a scale sweep, an overlap audit and injection. At 800 pixels on our prepared splits, median equivalent object side is 41.0 px on DIOR and 17.8 on DOTAv2; coverage and canvas cost 0.61–4.54 AP at fixed object size and 11.1–23.8 when scale varies, constant fill at most 0.99, and the training band shifts rankings by 4.64 points at 1280 px. Nominal zero-shot AP is 69.25 on DIOR, 50.43 on DOTAv2, 34.39 on FAIR1M and 1.42/2.62 on VisDrone val/test; raising COCO maxDets from 100 to 300 within the 300-prediction dump gains 1.40 AP and ground-truth injection 11.21, and the effects hold for Grounding DINO/LAE-DINO checkpoints, the band effect also for a YOLO-World pair. We provide the card and a registry linking each reported AP to its archived prediction or marking it missing, so that a reported AP becomes auditable across scales, platforms and prediction budgets.

## Highlights

- At 800 px, effective object size differs 2.3-fold between DIOR and DOTAv2.
- Coverage costs 0.61-4.54 AP at fixed size, 11.1-23.8 as scale varies.
- Zero-shot AP spans 34.4-69.3 on satellite sets and 1.4-2.6 on drone data.
- Raising COCO maxDets from 100 to 300 gains 1.40 AP without retraining.
- A six-field card makes aerial OVD evaluation conditions auditable.

## Benchmarks

The evaluation uses four public benchmarks. This repository does not redistribute their images or annotations.

| Benchmark | Role in the study | Published GSD | Native tile | Classes |
|---|---|---|---|---|
| DIOR | high-altitude aerial benchmark, large objects | 0.5–30 m | 800×800 | 20 |
| DOTAv2 | high-altitude aerial benchmark, small objects | 0.1–4.5 m | 1024×1024 | 18 |
| FAIR1M | fine-grained satellite benchmark | 0.3–0.8 m | 600×600 | 37 |
| VisDrone | low-altitude oblique drone benchmark, transfer boundary | platform-dependent (20–200 m altitude) | variable | 10 |

The open-vocabulary query vocabulary is the class-name list of each benchmark, with no prompt template. See [`docs/DATA.md`](docs/DATA.md) for sources and the dump provenance policy.

## Evaluation

### Installation

The dump-based tools need only CPU and a few Python packages:

```bash
git clone https://github.com/HxLyn/AERIAL_OVD_Audit.git
cd AERIAL_OVD_Audit
python -m pip install -r requirements.txt
python scripts/check_environment.py
python -m pytest -q tests
```

`pycocotools==2.0.7` is pinned because all numbers in the study were recomputed with it.

### Tools

| Script | Purpose |
|---|---|
| `code/tools/perclass_ap.py` | COCOeval AP, per-class AP, and the class mean; optional base/novel splits |
| `code/tools/pkl_to_coco.py` | convert a prediction pickle into COCO-format results |
| `code/tools/a4_inject_miss_miss.py` | oracle injection and candidate accounting on cross-scale dumps |
| `code/tools/check_pretrain_overlap.py` | image-level overlap audit against the LAE-1M manifest |
| `code/tools/make_grid_cfg.py` | generate the resampling grid configs used for the coverage and fill controls |
| `code/tools/make_crop_control.py` | fixed-side crop control |
| `code/figures/make_protocol_figures.py` | protocol figures (scale sweep, coverage, fill, candidate accounting) |
| `code/figures/make_rewrite_figures.py` | two-pair before/after figure |

### Quick start

Evaluate a DIOR zero-shot dump at `d = 0.5` with constant gray fill:

```bash
python code/tools/perclass_ap.py \
  --ann  /path/to/DIOR/DIOR_val.json \
  --pkl  /path/to/lae1m_zs_dior_d05_gray.pkl \
  --out  /tmp/aerial_ovd_eval --tag _zs_gray
```

Run the overlap audit against the LAE-1M manifest:

```bash
python code/tools/check_pretrain_overlap.py --root /path/to/LAE-FOD
```

`--root` is the directory that holds the benchmark folders (`DIOR/`, `DOTAv2/`, `FAIR1M/`, `VisDrone/`); the tool prints the image-level overlap for each split.

Inject ground-truth boxes into a DOTAv2 cross-scale dump and report the oracle headroom:

```bash
python code/tools/a4_inject_miss_miss.py \
  --gt   /path/to/DOTAv2/DOTAv2_val.json \
  --pkl  /path/to/lae_d1_t1152.pkl \
  --instances instances.csv \
  --out  /tmp/a4_miss_miss.json
```

`instances.csv` is the per-instance cross-scale table written by the candidate-accounting step; its columns and the matching rules are documented in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

Each script prints a summary and writes the per-image or per-instance details to `--out`. See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the full command set.

> **Scope of this release.** The evaluation code is complete enough to recompute the reported AP values from dumps. The zero-shot inference recipe in `code/configs/` expects an LAE-DINO checkout and its checkpoint; training code, training configs, checkpoints and the full prediction dumps are **not** included.

## Six-Field Card

A reported AP is comparable only when the conditions behind it are reported with it. The card has six fields:

| Field | Content |
|---|---|
| 1 | initialization, training band and pre-training overlap |
| 2 | effective object size `e` |
| 3 | coverage `η` and fill value |
| 4 | input short side and long-side cap |
| 5 | COCO maxDets and detector-side prediction cap |
| 6 | number of runs |

A worked DIOR example at `d = 0.5`, `S = 800`: LAE-1M initialization, 800-pixel training band, 68.5% training overlap and 0% validation overlap, `e ≈ 20.5` px, `η = 0.25`, gray fill, short side 800, long-side cap 1600, maxDets 100, prediction cap 300, one evaluation per checkpoint. The fill-in template is in [`docs/SIX_FIELD_TEMPLATE.md`](docs/SIX_FIELD_TEMPLATE.md).

## Reproduction

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) gives the commands for each table. [`docs/RESULTS.md`](docs/RESULTS.md) lists the reported numbers and the dump they come from, and [`metadata/DUMP_REGISTRY.csv`](metadata/DUMP_REGISTRY.csv) maps every AP to its dump, checkpoint and SHA-256 where available.

Selected numbers from the study:

| Item | Value |
|---|---:|
| Median equivalent object side, DIOR / DOTAv2 at 800 px | 41.0 / 17.8 px |
| Coverage and canvas, fixed `e` / as-run | 0.61–4.54 / 11.1–23.8 AP |
| Constant fill, black − gray | at most 0.99 AP |
| Training band, 1280 px, two-seed mean (Grounding DINO) | 4.64 AP |
| Training band, 1280 px, YOLO-World v8s (non-DETR control) | 12.1 AP |
| DOTAv2 maxDets 100→300 within the 300-prediction dump | +1.40 AP |
| FAIR1M LAE-1M zero-shot | 34.39 AP |
| VisDrone validation / test | 1.42 / 2.62 AP |

## TODO

- [x] Release dump-based AP evaluation (`perclass_ap.py`, `pkl_to_coco.py`)
- [x] Release oracle injection and candidate accounting (`a4_inject_miss_miss.py`)
- [x] Release pre-training overlap audit (`check_pretrain_overlap.py`)
- [x] Release resampling-config generator and fixed-side crop control
- [x] Release the six-field reporting card template
- [x] Release the protocol and before/after figure scripts
- [ ] Release the prediction dumps (GitHub Release or Zenodo; SHA-256 already listed in `metadata/DUMP_REGISTRY.csv`)
- [ ] Release training code and training configs (not part of this release)
- [ ] Add a one-command reproduction of every table
- [ ] Add conversion scripts for the DIOR, DOTAv2, FAIR1M and VisDrone COCO splits
- [ ] Add prompt-template variants for open-vocabulary queries
- [ ] Add a small demo dump so the quick start runs without downloading the full dumps

## License

- Code: MIT, see [`LICENSE`](LICENSE).
- Documentation and the reporting template: CC-BY-4.0, see [`LICENSE-DOCS`](LICENSE-DOCS).
- DIOR, DOTAv2, FAIR1M, VisDrone, LAE-1M and the LAE-DINO checkpoint retain their original licenses.

## Acknowledgement

We thank the providers of the DIOR, DOTAv2, FAIR1M and VisDrone benchmarks, and the LAE-DINO team for releasing the LAE-1M corpus and checkpoint used in this study.
