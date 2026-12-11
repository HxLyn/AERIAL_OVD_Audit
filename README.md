<div align="center">
<h1 align="center">AERIAL_OVD_Audit: Auditing the Evaluation Protocol of Aerial Open-Vocabulary Detection</h1>

<h4 align="center"><em>Xin He, &nbsp; Hongcheng Li, &nbsp; Jie Yang, &nbsp; Hu Lu✉</em></h4>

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
  <a href="#todo">TODO</a> |
  <a href="#citation">Citation</a>
</p>

## News

- [2026/12/11] Release the dump-based evaluation toolkit: COCO AP and per-class AP, oracle injection and candidate accounting, pre-training overlap audit, resampling-config generator, crop control, and the six-field reporting card template. **Training code and prediction dumps are not part of this release.**
- [2026/12/11] Release the figure scripts for the protocol figures (no model required).

## Abstract

Open-vocabulary detectors are increasingly used as the perception front end of aerial systems, including UAV vision-and-language navigation, where an instruction may name any landmark, vehicle, or piece of infrastructure. Their accuracy is usually reported as one aggregate COCO average precision (AP) at a nominal input side, which hides the photometric and geometric conditions behind the number: the resize-and-pad transform, the pre-training corpus overlap, and the truncation applied before scoring. This repository accompanies a study that (i) formalizes the resize-and-pad transform through effective object size, content coverage and fill value, and links it to the ground sampling distance; (ii) measures how these conditions, together with the evaluation cap, move AP on four public benchmarks; and (iii) turns the conditions into a six-field reporting card, so that a reported AP becomes an auditable and scoped comparison without retraining. The code here reproduces the measurement and reporting layer; it does not train a detector.

> The manuscript is under review. No preprint is hosted in this repository.

## Highlights

- **Dump-based evaluation, no GPU required.** Every reported AP can be recomputed from a prediction dump with `pycocotools`, so the protocol effects are reproducible without the training pipeline.
- **Protocol variables are measured, not assumed.** Effective object size, coverage and fill, pre-training overlap, and the evaluation cap are each isolated by a controlled comparison.
- **A reporting card, not another leaderboard.** Six fields are enough to make a score comparable across scales, platforms and prediction budgets.
- **Built for aerial OVD.** The benchmarks span satellite and high-altitude orthorectified imagery (DIOR, DOTAv2, FAIR1M) and low-altitude oblique drone imagery (VisDrone).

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
| Coverage and canvas, fixed `e` / as-run | 0.61–4.54 / 14.8–23.8 AP |
| Constant fill, black − gray | at most 0.99 AP |
| Training band, 1280 px, two-seed mean | 4.64 AP |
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

## Citation

If you use this evaluation protocol, the six-field card, or the code, please cite the manuscript (under review):

```bibtex
@article{he2026aerialovd,
  title   = {Same Input Size, Different Object Scale: How Evaluation Protocol Shapes Aerial Open-Vocabulary Detection},
  author  = {He, Xin and Li, Hongcheng and Yang, Jie and Lu, Hu},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  year    = {2026},
  note    = {under review}
}
```

Machine-readable metadata is in [`CITATION.cff`](CITATION.cff). No preprint is hosted in this repository; please cite the journal version once it is available.

## License

- Code: MIT, see [`LICENSE`](LICENSE).
- Documentation and the reporting template: CC-BY-4.0, see [`LICENSE-DOCS`](LICENSE-DOCS).
- DIOR, DOTAv2, FAIR1M, VisDrone, LAE-1M and the LAE-DINO checkpoint retain their original licenses.

## Acknowledgement

We thank the providers of the DIOR, DOTAv2, FAIR1M and VisDrone benchmarks, and the LAE-DINO team for releasing the LAE-1M corpus and checkpoint used in this study.
