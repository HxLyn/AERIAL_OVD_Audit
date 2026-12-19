# Numerical evidence

`current/` contains evidence for the current manuscript, including paired class AP, candidate pools, query/geometry controls, matched crossed comparisons and annotation/density checks.

Sibling directories preserve earlier numerical records for DIOR, VisDrone and parent-separated DOTAv2. A large bootstrap draw file is gzip-compressed. Decompress it to a separate working directory when a workflow expects raw NPY.

`current/paired_ap.npz` supports candidate-pool replay. `current/cross/crossed_ap.npz`, `curves.npz`, `RESULTS.json` and `dev_lock.json` support matched crossed replay. Observed test AP is index 0 and later indices are paired bootstrap draws.

Per-image predictions can be regenerated using supplied adapters and official data/weights. Historical seals refer to original execution bytes. Use `metadata/SHA256SUMS` to verify published files.
