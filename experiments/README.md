# Experiment source

`reference_workspace/` preserves original server-side sibling relationships, with training configs, inference, conversion, matching, bootstrap, selection and sensitivity code.

`local/` includes local preparation, orchestration, transfer and verification scripts. Some operational scripts require SSH/Linux tools and use neutral host/path placeholders.

`manuscript/` contains figure/table generation and numerical checks.

Consult the [experiment map](../docs/EXPERIMENTS.md) for final versions. Several controllers record corrected attempts of the same analysis. They should not all be launched in sequence.
