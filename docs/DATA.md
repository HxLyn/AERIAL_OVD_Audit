# Data sources and splits

Obtain datasets from official project pages. Benchmark images are downloaded separately.

| Dataset | Official source | Use |
|---|---|---|
| DIOR | [Original DIOR project](http://www.escience.cn/people/JunweiHan/DIOR.html) and [LAE-DINO author instructions](https://github.com/jaychempan/LAE-DINO) | Development/test selection |
| DOTAv2 | [DOTA official dataset page](https://captain-whu.github.io/DOTA/dataset.html) | Parent-separated horizontal-box recipe comparison |
| VisDrone2019-DET | [Official VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset) | Transfer and ignore-region checks |
| LAE-1M | [LAE-DINO author project](https://github.com/jaychempan/LAE-DINO) | Exposure investigation |
| DIOR-RSVG | [DIOR-RSVG author project](https://github.com/ZhanYang-nwpu/RSVG-pytorch) | OTA exposure investigation |
| FAIR1M | [Official FAIR1M project](https://www.gaofen-challenge.com/benchmark) | Legacy toolkit diagnostics |

Some older official pages may be unavailable. Follow author-linked distribution instructions where available.

## Split records

Original DIOR uses 586 development and 11,738 test images. The associated project training split contains 11,139 images. The development split's origin and its role in upstream fine-tuning/checkpoint selection remain unresolved.

Parent-image assignments, manifests and integrity checks are retained with the DOTAv2 source/evidence identified by `EXPERIMENTS.md`. The earlier legacy tile split is diagnostic. Current DOTA results use parent-separated retraining.

VisDrone conversion and scoring source is under `experiments/reference_workspace/_p8_20261217`, with numerical evidence in `artifacts/visdrone`.

Filenames and image/group IDs are retained where collected. Geographic region labels were unavailable and are not inferred.

## Data dictionary

A category inventory contains five category IDs. DIOR IDs follow the names and groups in the crossed `PLAN.json`. Array class order follows the associated plan/result metadata. Do not substitute alphabetical order.

Paired bootstrap group draws must be shared across models and conditions. Replacing them with independent model draws changes the uncertainty calculation.


## Published image manifests

The splits/ directory includes DIOR project-training, development, padded-development and test image manifests, the official DIOR train/val/test ID lists used in the audit, and DOTAv2 tile-to-parent assignments. Names and IDs establish which images were evaluated. They do not establish upstream training exclusion.

Historical acquisition helpers now read DIOR_TEST_ARCHIVE, a local archive obtained through the official project instructions. They no longer direct readers to a dataset mirror. Original archive/image checks remain enabled. If an official distribution uses a repackaged archive, investigate its per-image correspondence and record a new plan instead of bypassing the checksum.
