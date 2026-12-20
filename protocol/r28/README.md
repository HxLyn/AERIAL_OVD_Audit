# R28 protocol evidence

Numerical evidence for *A Protocol for Evaluating Inventory-Based Selection of Open-Vocabulary Aerial Detectors*.

This directory extends the v2.0.0 audit release. It separates the update to a fixed detector from the additional gain of inventory-specific selection. Both choices use development information and are evaluated on held-out images under the same condition.

## CPU replay

Use Python 3.10 or 3.11 with NumPy. From the repository root run the following commands.

```bash
python protocol/r28/tools/verify_assignment.py
python protocol/r28/tools/verify_holdout.py
python protocol/r28/tools/verify_matched.py
python protocol/r28/tools/balanced_tasks.py
python protocol/r28/tools/verify_checksums.py
```

The balanced replay regenerates the existing 100,000 task-set analysis using the archived seed. It performs no model inference, image sampling or new empirical experiment. It rewrites evidence/balanced_summary.json. NumPy versions may cause negligible floating-point differences. The assignment check writes qa/assignment-check.json. The holdout check writes qa/holdout_means.csv and leaves the archived input unchanged. Checksums cover immutable inputs and scripts, excluding replay output and the regenerated balanced summary.

## Evidence and meaning

| File | Content and use |
|---|---|
| evidence/balanced_input.json | DIOR per-class development and test AP, category groups and locked choices for existing presentation conditions |
| evidence/balanced_summary.json | Archived 100,000-draw task-design summary, conditional on fixed images and AP |
| evidence/matched_RESULTS.json | Twelve matched inventory comparisons, six geometry/query conditions, paired interval summaries and contrasts |
| evidence/dior_repeats.csv | 1,200 repeated DIOR holdout records |
| evidence/dota_repeats.csv | 2,400 repeated DOTAv2 holdout records across conditions |
| evidence/holdout_means.csv | Six 1280-pixel DOTAv2 summaries from 200 parent partitions per setting |
| evidence/dota_configs/ | Four D0/D1 configuration snapshots, with absolute local checkout prefixes replaced by a placeholder |
| provenance.json | Original and public hashes, including declared adaptations |

CSV columns retain source identifiers. `side` is target input size, `seed` identifies a training run, `dev_units` is development-group count and `repeat` identifies a repeated partition. AP fields use percentage points. `fixed_reference_test_ap` evaluates the 800-selected reference at the target condition. `fixed_condition_test_ap` evaluates the condition-matched development-selected fixed detector. `selection_test_ap` evaluates the inventory selection. `holdout_gain` and `holdout_gain_condition` subtract those references, respectively. Repeated partitions overlap and are not independent experiments.

In matched JSON, `point` is the estimate and `ci95` is the archived 95% paired image-group bootstrap interval conditional on the retained inventories and development choices. `native400` in this existing matched analysis extracts the complete 400-pixel content from its padded canvas and preserves the scene extent. It does not describe the cancelled DIOR E2 centre-crop proposal. Model keys `lft`, `zs`, `itc` and `ota` retain the existing release definitions.

## Reproduction boundary

These scripts reproduce task recombination, the finite-sum assignment identity, holdout aggregation and matched-summary arithmetic from retained numerical records. They do not independently regenerate image-level AP or all bootstrap intervals. The R28 addition does not include all images, annotations, predicted boxes or matching caches. The earlier release contains its own replay inputs and scope in docs/VALIDATION.md. Benchmark data and model weights remain available from their original providers under their terms. No new detector training or inference was performed for this release.

The D0/D1 snapshots are Grounding-DINO-initialized LAE-DINO configurations. `${LAE_DINO_ROOT}` and `${CHECKPOINT_ROOT}` are documentation placeholders and require path configuration before use. Local parent separation does not establish absence of upstream exposure. DIOR development-list reuse, uncertain OTA image overlap and evaluation on known benchmark categories remain limitations. Balanced task-design ranges describe variation in category combinations and are not image-sampling confidence intervals. The fixed-reference decomposition is an arithmetic identity.

## Licences

First-party scripts follow the repository MIT licence and documentation follows LICENSE-DOCS. Configuration snapshots derive from the LAE-DINO recipes and retain upstream terms as described in THIRD_PARTY_NOTICES.md. Public benchmark-derived numerical evidence must be used with the original benchmark terms. No benchmark images, model weights, private manuscript drafts, author correspondence, or training credentials are included.
