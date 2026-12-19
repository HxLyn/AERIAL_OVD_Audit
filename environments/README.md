# Recorded environments

`recorded_versions.json` records installed Python/package versions read from the original environments. A null value means a package was absent. These are observations of separate environments.

| Workflow | Environment |
|---|---|
| LAE-DINO original inference | `lae` |
| ITC, OTA, Ultralytics and most CPU scoring | `lae_torch2` |
| MMYOLO YOLO-World adapter | `yolo-world` |
| Older seed diagnostics | `mbseed` where applicable |

Use each model's upstream installation instructions and corresponding version record. Root requirements support CPU replay and tests.

## Source revisions

| Project | Recorded revision |
|---|---|
| LAE-DINO | `6d019eaf5e89e0cb283951ee6ecda60d8651ad78` |
| ITC-OVAD | `a9cf52850fead3447c6a9c8ae1c00634a088e4cf` |
| OpenRSD diagnostic | `0627b8a5b90d98e6d38cc8a8844eb12b158bef9b` |

LAE patches and imported runtime modules are under `third_party/runtime`. Historical environment excerpts are retained in `historical/` and should be interpreted with their run logs.

For COCO matching/scoring use the recorded model environment and requirements-scoring.txt. The portable replay does not import pycocotools.
