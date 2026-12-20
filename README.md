# AERIAL_OVD_Audit

Code and numerical evidence for **A Protocol for Evaluating Inventory-Based Selection of Open-Vocabulary Aerial Detectors**

The study asks whether choosing an aerial detector for a short category inventory on development images improves accuracy on held-out images. It examines input size, scoring limits, category composition, candidate pools, query length and image presentation.

## R28 protocol update

Version 2.1.0 adds [R28 protocol evidence and CPU checks](protocol/r28/README.md). The existing v2.0.0 artifacts and validation describe the earlier release. The R28 addition contains arithmetic and task-recombination replay, not a complete image-level AP rerun.

## Quick start

Use Python 3.10 or 3.11 for the portable numerical replay.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce_results.py --out outputs/replay
```

The replay reconstructs all 15,504 five-category inventories for five candidate pools at two input sizes and two default-model rules. It also checks six geometry/query conditions for 12 matched inventories against the retained bootstrap curves. No GPU, images or weights are needed.

The original DIOR rule has approximately -0.397 AP points mean test gain. The replay verifies 3,479 switches, including 2,919 harmful switches. These values apply to the original candidate pool and specified padded 400-pixel input protocol.

## Contents

| Location | Contents |
|---|---|
| [experiments](experiments/README.md) | Training, inference, scoring, conversion, sensitivity and figure scripts |
| [artifacts](artifacts/README.md) | Class AP, matched-inventory curves, decisions and numerical evidence |
| [logs](logs/README.md) | Complete retained execution logs with private paths normalized |
| [models](docs/MODELS.md) | Official download pages, filenames and recorded hashes |
| [data](docs/DATA.md) | Official dataset sources and [image manifests](splits/README.md) |
| [environments](environments/README.md) | Separate recorded model environments |
| [reproduction guide](docs/REPRODUCE.md) | CPU replay and raw experiment setup |
| [experiment map](docs/EXPERIMENTS.md) | Final runs, diagnostic versions and evidence locations |
| [validation](docs/VALIDATION.md) | Checks performed for this release |
| [metadata](metadata/README.md) | Provenance, experiment coverage and integrity records |

## Experimental scope

The primary DIOR result uses the original candidate pool and development-frozen rule. Candidate expansions and prompt/geometry controls are identified separately. DOTAv2 uses parent-separated tiles and horizontal boxes. Its training recipes vary in multiple settings. VisDrone provides a low-accuracy transfer setting.

Current manuscript evidence is under `artifacts/current/`. Earlier scripts and logs include unsuccessful or superseded runs. [The experiment map](docs/EXPERIMENTS.md) identifies versions used for reported results.

## Models and data

Obtain weights from [official sources](docs/MODELS.md) and data from [official dataset pages](docs/DATA.md). Model weights and benchmark images are downloaded separately.

## Citation and licences

Use [CITATION.cff](CITATION.cff). First-party code uses the established [MIT licence](LICENSE). Documentation and the reporting template use [CC BY 4.0](LICENSE-DOCS). Third-party components retain their licences as listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

See [CHANGELOG.md](CHANGELOG.md) for version 2.0.0.
