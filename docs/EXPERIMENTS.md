# Experiment map

Current numerical evidence is under `artifacts/current/`. The table distinguishes primary results, exploratory analyses and historical diagnostics. Paths below are relative to the repository root.

| Experiment | Status | Reference source | Evidence |
|---|---|---|---|
| Original development-frozen DIOR rule | primary | `_p1_20261217`<br>`_r5_20261213`<br>`_r6_20261213` | `artifacts/current/paired_ap.npz`<br>`artifacts/current/test_scores.npz`<br>`artifacts/dior_table3`<br>`releases/selection_audit_R13_20261218` |
| ITC and OTA candidate pools | exploratory | `_p1b_20261217`<br>`_r13_ota_20261218_v1` | `artifacts/current/candidate_results.json`<br>`artifacts/current/paired_ap.npz` |
| YOLO candidate implementation diagnostics | diagnostic | `_r13_yw21l_20261218_v2`<br>`_r13_yoloe_eval_20261218_v1`<br>`_r13_yoloe_20261218` | `artifacts/current/candidate_results.json`<br>`artifacts/current/without_yolo.json` |
| Development sensitivity and conservative rules | sensitivity | `_p5_20261217` | `artifacts/dior_stability`<br>`artifacts/dior_inventory`<br>`artifacts/current/without_yolo.json` |
| Image exposure, duplicates and annotation checks | audit | `_r6_20261213`<br>`_p1_20261217`<br>`_p1b_20261217` | `artifacts/dior_primary`<br>`artifacts/current/sensitivity` |
| DOTAv2 parent-separated Grounding DINO recipes | recipe_comparison | `_r6_20261213` | `artifacts/dota_seed1`<br>`artifacts/dota_two_seeds` |
| DOTAv2 Y640/Y960 two-seed recipes | recipe_comparison | `_p2a_20261217`<br>`_p2b_20261217` | `artifacts/dota_two_seeds` |
| Scoring limits, object area, density and GSD | sensitivity | `_p34_20261217` | `artifacts/dota_gsd_density`<br>`artifacts/dota_seed1`<br>`artifacts/dota_two_seeds` |
| VisDrone transfer and ignore-region checks | transfer | `_p8_20261217` | `artifacts/visdrone` |
| Presentation geometry controls | exploratory | `_r13_20261218_v3` | `artifacts/current/geometry_results.json` |
| Restricted-query inference controls | exploratory | `_r13_short_20261218_v3` | `artifacts/current/short_query_results.json` |
| Unified candidate/query/geometry comparison | exploratory | `_r14_cross_20261218_v1` | `artifacts/current/cross` |
| Figure/table generation and consistency checks | presentation |  | `artifacts/current` |

## Entry points and interpretation

### Original development-frozen DIOR rule

The _p1 directory also includes independent DIOR sensitivity. Primary arrays are replayed by scripts/reproduce_results.py.

Main retained files include `experiments/reference_workspace/_p1_20261217/pipeline11.sh`, `experiments/reference_workspace/_p1_20261217/match11.py`, `experiments/reference_workspace/_p1_20261217/evaluate11.py`, `experiments/reference_workspace/_p1_20261217/choose.py`.

### ITC and OTA candidate pools

Retain source-exposure limitations and both default-model rules.

Main retained files include `experiments/reference_workspace/_p1b_20261217/itc.py`, `experiments/reference_workspace/_p1b_20261217/analyzeB.py`, `experiments/reference_workspace/_r13_ota_20261218_v1/candidate.py`, `experiments/reference_workspace/_r13_ota_20261218_v1/freeze.py`, `experiments/reference_workspace/_r13_ota_20261218_v1/controller.py`.

### YOLO candidate implementation diagnostics

World-L v2 is corrected. Earlier v1 remains historical. Low scores do not support a model-family generalization.

Main retained files include `experiments/reference_workspace/_r13_yw21l_20261218_v2/candidate.py`, `experiments/reference_workspace/_r13_yw21l_20261218_v2/adapter.py`, `experiments/reference_workspace/_r13_yw21l_20261218_v2/server_recheck.py`, `experiments/reference_workspace/_r13_yoloe_eval_20261218_v1/candidate.py`.

### Development sensitivity and conservative rules

Includes development resampling, margins and conservative gates. Local P6P7 adds inventory/decomposition work.

Main retained files include `experiments/reference_workspace/_p5_20261217/study.py`, `experiments/reference_workspace/_p5_20261217/gate2.py`, `experiments/reference_workspace/_p5_20261217/check_gate.py`.

### Image exposure, duplicates and annotation checks

Pixel checks establish only the tested overlaps. Unknown upstream membership remains unknown.

Main retained files include `experiments/reference_workspace/_r6_20261213/get_dior.py`, `experiments/reference_workspace/_p1_20261217/audit.py`, `experiments/reference_workspace/_p1b_20261217/source_check.py`, `experiments/reference_workspace/_p1b_20261217/open_overlap.py`.

### DOTAv2 parent-separated Grounding DINO recipes

Use retrained parent-separated D0/D1 results. Training scale, cropping and compute change jointly.

Main retained files include `experiments/reference_workspace/_r6_20261213/split.py`, `experiments/reference_workspace/_r6_20261213/configs.py`, `experiments/reference_workspace/_r6_20261213/queue.sh`, `experiments/reference_workspace/_r6_20261213/eval.sh`, `experiments/reference_workspace/_r6_20261213/score.py`.

### DOTAv2 Y640/Y960 two-seed recipes

The two directories use different training seeds. Inputs, parameters and logs are retained.

Main retained files include `experiments/reference_workspace/_p2a_20261217/setup3.py`, `experiments/reference_workspace/_p2a_20261217/train2.py`, `experiments/reference_workspace/_p2a_20261217/export.py`, `experiments/reference_workspace/_p2a_20261217/evaluate3.py`, `experiments/reference_workspace/_p2a_20261217/pipeline3.sh`, `experiments/reference_workspace/_p2b_20261217/setup3.py`, `experiments/reference_workspace/_p2b_20261217/train2.py`, `experiments/reference_workspace/_p2b_20261217/export.py`, `experiments/reference_workspace/_p2b_20261217/evaluate3.py`, `experiments/reference_workspace/_p2b_20261217/pipeline3.sh`.

### Scoring limits, object area, density and GSD

Same-prediction rescoring differs from rerunning inference. GSD/area proxies do not establish geographic independence.

Main retained files include `experiments/reference_workspace/_p34_20261217/rematch.py`, `experiments/reference_workspace/_p34_20261217/bootstrap.py`, `experiments/reference_workspace/_p34_20261217/integrity.py`.

### VisDrone transfer and ignore-region checks

Low absolute AP and small switching margins limit interpretation.

Main retained files include `experiments/reference_workspace/_p8_20261217/infer.py`, `experiments/reference_workspace/_p8_20261217/score.py`, `experiments/reference_workspace/_p8_20261217/replay.py`, `experiments/reference_workspace/_p8_20261217/base.py`.

### Presentation geometry controls

v3 is final. v1/v2 document preceding corrections.

Main retained files include `experiments/reference_workspace/_r13_20261218_v3/geometry.py`, `experiments/reference_workspace/_r13_20261218_v3/r13geometrymeta.py`, `experiments/reference_workspace/_r13_20261218_v3/controller.py`.

### Restricted-query inference controls

v3 is final. Scoring a subset of a full query differs from rerunning with five names.

Main retained files include `experiments/reference_workspace/_r13_short_20261218_v3/prompt.py`, `experiments/reference_workspace/_r13_short_20261218_v3/controller.py`.

### Unified candidate/query/geometry comparison

The folder retains its v1 name. Its final PLAN and EXECUTION describe corrected v2 matched development inputs. Earlier unmatched-reference outputs are diagnostic.

Main retained files include `experiments/reference_workspace/_r14_cross_20261218_v1/design.py`, `experiments/reference_workspace/_r14_cross_20261218_v1/worker.py`, `experiments/reference_workspace/_r14_cross_20261218_v1/analysis.py`, `experiments/reference_workspace/_r14_cross_20261218_v1/controller.py`, `experiments/reference_workspace/_r14_cross_20261218_v1/PLAN.json`, `experiments/reference_workspace/_r14_cross_20261218_v1/EXECUTION.json`.

### Figure/table generation and consistency checks

See experiments/manuscript and experiments/local/experiments_20261218_R14.

## Historical versions

R13 geometry v1/v2, short-query v1/v2 and World-L v1 are retained as earlier attempts. Use geometry v3, short-query v3 and World-L v2 for the final corresponding analyses. The crossed directory uses the corrected plan stored inside its original v1-named directory. Its deviation record identifies the unmatched-development reference issue corrected before final testing.

The early toolkit and dump registry remain for traceability. The legacy DOTAv2 tile split is excluded from the current parent-separated training comparison.

## Raw workflow

Prepare data and the model environment, materialize sources, render configs for local paths, and create a new run plan before launching. Source files retain historical input checks and controllers. A published CPU replay validates retained numerical results. It does not establish that an unconfigured raw controller can run on a different machine.
