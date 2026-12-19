# Exploratory reanalysis accompanying R13

This note records CPU reanalysis of the retained R13 AP arrays and matched-score records. It did not load models or rerun inference. The same DIOR test images had already been examined, so these calculations are exploratory and do not provide an independent confirmation.

## Candidate-pool sensitivity

Removing YOLO-World from the original L-ft/ZS/YOLO-World pool leaves all 15,504 development decisions unchanged. The 400-pixel mean test gain remains −0.397 AP (95% paired image-bootstrap interval −0.492 to −0.291), with 3,479 switches, of which 2,919 are harmful. This supports the stability of the original negative result to removing YOLO-World. It does not resolve the upstream exposure history of L-ft.

The selected baseline affects the expanded-pool comparison. For L-ft/ZS/ITC-OVAD/OTA-Det-L at 400 pixels, selection against the 800-pixel development default yields +0.529 AP (95% interval +0.273 to +0.775). Selection against the default chosen at the evaluated size yields +1.046 AP (95% interval +0.824 to +1.268). At 800 pixels, the corresponding gains are −0.024 AP (95% interval −0.029 to −0.019) and the same value under either rule. These are exploratory extensions on previously examined test images. OTA-Det-L training overlap with the DIOR evaluation images remains unresolved.

For the ZS/ITC-OVAD pool at 400 pixels, the 800-pixel development default is ITC-OVAD and the test gain is −1.805 AP (95% interval −2.121 to −1.453). Choosing the default at the evaluated size selects ZS and gives +1.114 AP (95% interval +1.002 to +1.209), with the inventory-level selection decisions unchanged. This contrast illustrates sensitivity to the definition of the global default.

## Target-count stratification

The development set averages 5.766 annotated objects per image and the test set averages 10.601. Under the original L-ft/ZS selection rule, the mean test gain is −0.397 AP overall. It is −0.549 AP for test images with at most two objects, −0.680 AP for images with three or four objects, and −0.452 AP for images with at least five objects. Reweighting these three test groups to match their development-set proportions gives −0.436 AP.

All three subgroups retain support for all 20 categories. The stratification and reweighting use target counts only. No confidence intervals were calculated for these subgroup estimates, and the procedure does not adjust for category composition, object size, or geographic variation. It should not be interpreted as a causal analysis of density.

## Geometry comparison

For the same 400-pixel content, the observed mean per-class AP change from the padded canvas to the native crop is +3.184 for L-ft and −11.646 for ITC-OVAD. These opposite changes warrant reporting the condition explicitly. The class-level table does not isolate padding implementation, positional encoding, or training-distribution effects, so the cause remains undetermined.

## Files and validation

The numeric tables are in this directory. `scripts/recompute_selection.py` regenerates the selection summaries and inventory decisions from the released AP arrays. Target-count and geometry tables are supplied as results because their reconstruction requires retained image-level matching records that are not included here. The original analysis also independently checked its reproduced point estimates and intervals against the archived arrays. Density subgroup intervals were not computed.
