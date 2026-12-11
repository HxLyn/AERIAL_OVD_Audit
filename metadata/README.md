# Metadata

- `DUMP_REGISTRY.csv`: one row per reported AP. Columns: dump id, checkpoint,
  dataset, split, short side, content fraction d, fill, maxDets, prediction cap,
  file, status, checkpoint SHA-256, prompt mode, split file.
- `environment.txt`: exact Python/PyTorch/mmengine/pycocotools versions used for
  the reported evaluations.

The registry is the authoritative map from a number in the manuscript to its
dump. `status` is one of `verified`, `partial`, or `archived control`.
