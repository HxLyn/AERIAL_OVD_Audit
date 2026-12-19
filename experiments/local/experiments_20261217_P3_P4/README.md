# How to reproduce the supplementary DOTAv2 analysis

## Local (no SSH or GPU)

From this directory with Python, NumPy and Matplotlib:

```text
python integrity.py check
python analyze.py --p4
python verify.py --p4
python draw.py --p4
```

Use `--p4` to include the fixed-reference area analysis. Run on a copy if preserving exact timestamps: output tables and plots are regenerated in place. Paths read from the project are `../review/R9_TWO_SEEDS_20261217/evidence/` and `../R9_preview_20261215_seed1/evidence/`. The original metadata, `new/*.npz` and ranked per-tile matches from `stats/` are required; the raw prediction pickles stay on the original host. Seed 1 matches are under the preview; Seed 2 matches are under the review. Never execute the old training or scoring queue for this analysis.

`results/gt.npz` contains the flattened COCO HBBs (category, tile, x, y, w, h) and 18 × 4033 GT counts. `results/p3/` stores the linked/unlinked and six GSD × density cells, `results/p4/` the reference-area bins. Each matrix is 2001 × 18: original estimate first, then paired draws. P3 has only the fixed requested classes; P4 uses all available classes in row 0, then draws only for classes supported in that bin. Empty or out-of-scope entries are NaN. `results/area/` contains point AP and ranked area-specific match records: tile ID, TP bits and ignore bits for the ten IoU thresholds; predictions ignored at every threshold can be omitted. `results/digests.json` links sources and outputs. The remote record step checks the 12 raw digests against their scoring metadata; `integrity.py check` verifies that against the local registry and compares SHA-256 of local evidence and new files. It does not reload remote raw boxes.

`verify.py` independently reconstructs precision envelopes in NumPy, including first and last paired draws for selected classes (4 for P3; 1, 2 and 8 for P4). `analyze.py` reconstructs parent draws and checks both parent-count and tile-weight hashes, old Seed 1 and C16 results, and all supported per-draw missingness against GT. P3 uses existing within-tercile results; P4 is not estimated by filtering global TP flags.

## Raw replay on original host (optional)

Use a **fresh** directory beside `_r6_20261213` with the same reference inputs and the archived `lae_torch2` environment. Copy PLAN.md, rematch.py, rematch.sh, bootstrap.py, weighted.cpp, after.sh, integrity.py into it. The existing run is `_p34_20261217`, not a rerun target. Use LF line endings for Linux shell scripts. For hash comparison retain original file bytes. `ssh34.py` was only used for transport and does not run on import as a library.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
g++ -O3 -shared -fPIC -fopenmp weighted.cpp -o weighted.so
nice -n 15 python -u bootstrap.py p3 > p3.log 2>&1
nice -n 15 bash rematch.sh > rematch.log 2>&1
nice -n 15 bash after.sh > p4.log 2>&1
python integrity.py record
```

The original run overlapped independent P3 and rematching jobs, with at most four OpenMP threads for resampling and three single-thread rematching processes. `after.sh` requires the successful rematching marker and all eight per-export verifications. Raw rematching is limited to the primary 800 and 1280 sides. The 640 sensitivity for P3 uses archived matches only. The abovementioned scripts never use DIOR test labels or change P1.

## Tables

- `groups.csv`, `support.csv`, `composition.csv`: parent/tile counts, missingness by class, exploratory object- and class-weighted composition; the all-category class-weighted column averages categories present, only C8 should be compared directly across six cells.
- `contrasts.csv`: G and J by seed and equal mean. `SM`, `ML`, `SL`, `SML` identify the fixed common class set, not pooled areas. The order of subtraction is literal. `complete` excludes row 0. Blank bounds mean fewer than 1,900 complete draws; no replacement by marginal intervals.
- `area_AP.csv`: absolute recipe AP and its change. `class_J.csv`, `leave_one_out.csv`: individual class shifts and leave-one-class-out means. `class_size.csv`, `spearman.csv`: descriptive correlations, with blank `removed` meaning all C16.
- `gsd_density.pdf`, `object_size.pdf` and PNG previews: supplementary figures drawn from `contrasts.csv`. P3 link contrast = linked minus unlinked. P4 plots use different fixed categories in the two panels.
- `area_switches.csv`: descriptive D0 to D1 switch counts from paired draws, post-plan, not an independent test.
