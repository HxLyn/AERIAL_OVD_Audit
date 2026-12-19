# R13 DIOR selection audit materials

This directory accompanies the R13 manuscript revision dated 18 December 2026. It contains the numerical inputs and analysis outputs for the DIOR model-selection, prompt-independent geometry, and exploratory sensitivity analyses reported in that revision.

## Recompute the selection analysis

Requirements are Python 3.10 or later and NumPy. No GPU, model checkpoint, benchmark image, or annotation file is required.

From this directory, run:

```bash
python scripts/recompute_selection.py
```

The script creates a timestamped directory under `results/recomputed/` containing a summary for each candidate pool, content size, and default-model rule, plus per-inventory development decisions and test gains. It also checks that the primary two-model, 400-pixel result matches the archived value. The two-sided 95% interval uses the paired image-bootstrap draws stored in the released arrays.

The original four-model arrays include L-ft, ZS, YOLO-World, and ITC-OVAD. The expanded arrays include the same models plus OTA-Det-L. The script evaluates the four pools used in the manuscript: L-ft/ZS, ZS/ITC-OVAD, ZS/ITC-OVAD/OTA-Det-L, and L-ft/ZS/ITC-OVAD/OTA-Det-L. It compares a default chosen by the 800-pixel development mean with one chosen at the evaluated content size. The 400-pixel condition uses 400-pixel image content on the study's 800-pixel padded canvas.

## Files

| Path | Contents |
|---|---|
| `data/table3_ap_arrays.npz` | Per-category DIOR AP point estimates and paired resampling draws for the original candidate models, development and test splits, and 400, 560, and 800 pixel content settings. |
| `data/expanded_pool_ap_arrays.npz` | Per-category DIOR AP point estimates and paired test-resampling draws for the expanded candidate pool at 400 and 800 pixels. |
| `results/pool_summary.csv` | Candidate-pool selection summaries, including both default-model rules. |
| `results/inventory_decisions.csv` | Per-inventory decisions and test gains for each reported pool and content size. Category IDs refer to the ordered list below. |
| `results/geometry_by_class.csv` | Per-class AP for the padded, native-crop, and enlarged-content comparisons. |
| `results/density_summary.csv`, `results/density_details.json` | Exploratory target-count subgroup and reweighting results. The analysis reports point estimates only. |
| `results/margin_bins.csv`, `results/margin_thresholds.csv`, `results/margin_sensitivity.png` | Exploratory development-margin sensitivity summaries. |
| `results/official_xml_sensitivity.json` | Sensitivity to using the official development XML annotations with the test scores and baseline held fixed. |

### DIOR category order

The category IDs in the released arrays and decision table follow this order:

1. airplane
2. airport
3. groundtrackfield
4. harbor
5. baseballfield
6. overpass
7. basketballcourt
8. ship
9. bridge
10. stadium
11. storagetank
12. tenniscourt
13. expressway service area
14. trainstation
15. expressway toll station
16. vehicle
17. golffield
18. windmill
19. chimney
20. dam

Array dimensions are documented in `DATA_DICTIONARY.csv`. In each AP array, the first row is the observed point estimate and subsequent rows are paired image-bootstrap draws. Bootstrap draws condition on the fixed checkpoints and development-set choices. They do not quantify training-seed or upstream checkpoint-selection uncertainty.

## Interpretation and scope

The included reanalysis reuses the study's already examined DIOR test images. Candidate-pool extensions, density-stratified summaries, margin thresholds, and geometry comparisons are exploratory analyses on those images. They do not constitute a new independent confirmation set. Density summaries have no confidence intervals. The origin of the 586-image development split and its use in upstream checkpoint selection remain unverified. Potential overlap between OTA-Det-L training imagery and the DIOR evaluation images also remains unresolved. The geometry comparison describes observed changes and does not identify their cause.

These files contain derived AP values and resampling arrays. They do not contain benchmark images, source annotations, model weights, prediction-box dumps, server records, or image-level identifiers. The benchmark and model sources retain their own terms. Code is covered by the repository's MIT license. Documentation is covered by `LICENSE-DOCS`.

## Integrity

`SHA256SUMS.txt` records SHA-256 hashes for the files in this release directory, excluding the checksum file itself. Verify from the repository root with:

```bash
python -c "import hashlib,pathlib; p=pathlib.Path('releases/selection_audit_R13_20261218'); [(print('OK' if hashlib.sha256((p/line.split('  ',1)[1]).read_bytes()).hexdigest()==line.split('  ',1)[0] else 'FAIL',line.split('  ',1)[1])) for line in (p/'SHA256SUMS.txt').read_text().splitlines()]"
```
