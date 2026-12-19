# Reproducing the analyses

## Portable numerical replay

Install `requirements.txt` in a fresh Python environment and run from the repository root

```bash
python -m pytest -q
python scripts/reproduce_results.py --out outputs/replay
```

Choose a new output directory. The command writes `candidate_pools.csv`, `inventory_decisions.csv.gz`, `crossed_results.json` and `verification.json`.

AP values are percentage points. Development choices use the first candidate within 1e-10 of the largest mean. Test arrays contain the observed sample at index 0 and paired bootstrap draws afterward. Decisions remain fixed across test draws. Intervals condition on the saved development decisions, candidate pool, input protocol and sampled image groups.

This replay starts from retained class AP arrays. Original scoring, grouped matching, bootstrap and sensitivity source is under `experiments/`. Repeating detector training and prediction export requires model-specific environments and data.

## Raw experiment setup

Use Linux and NVIDIA CUDA for the archived model workflows. Keep model environments separate.

1. Download data from [official dataset sources](DATA.md) and weights from [author sources](MODELS.md).
2. Check out LAE-DINO at `6d019eaf5e89e0cb283951ee6ecda60d8651ad78`. Apply `third_party/runtime/lae-dino.patch` from that checkout root. Copy `third_party/runtime/lae-overlay/` into the checkout while preserving relative paths.
3. Use the ITC and OpenRSD revisions listed in `environments/README.md`. Set up YOLO-World and OTA with their own dependencies. The OTA runtime source used by the adapter is under `third_party/runtime/ota-engine/`.
4. Recreate the config data layout, including `data/LAE-FOD/annotations/` and `data/LAE-FOD/images/`. Follow retained split records and conversion code. Use parent-separated DOTAv2 assignments for the current DOTA results.
5. Materialize archived sources to a new directory.

```bash
python scripts/materialize_workspace.py   --workspace /path/to/LAE-DINO-clean   --conda-root /path/to/conda   --data-root /path/to/LAE-DINO
```

The helper copies source files and substitutes normalized roots. Install the upstream checkout/overlay into that workspace. Inspect additional weight, encoder and data paths in the selected config. The helper does not download dependencies or start jobs.

## Entry points and historical checks

Training launchers and generated configs are mapped in `EXPERIMENTS.md`. The model frameworks provide the underlying entry points, for example

```bash
python mmdetection_lae/tools/train.py /path/to/generated_config.py
python mmdetection_lae/tools/test.py /path/to/eval_config.py /path/to/checkpoint.pth
```

Use the task configuration identified by the experiment map. DIOR/ITC/OTA adapters and query/geometry workers retain task-specific dispatch and argument parsing.

Archived controllers contain historical input hashes, plan seals, GPU assignments and resume markers. Normalization changes file bytes. For a new raw run, create a new run directory and generate a plan with hashes of the actual files and inputs. Preserve development selection before test inference. Historical seals remain evidence of original execution and cannot validate altered public bytes. The public SHA256 manifest validates release files.

## Validation boundary

Release preparation verified numerical replay and source/static checks. Training and GPU inference were not rerun. Model-specific setup and raw reruns require validation in the target environment. Original executions and corrections are documented by retained logs.

## OTA tokenizer setup

Download the SigLIP2 directory specified in the archived configuration, including tokenizer JSON files and the model file. The historical adapter runs from its own directory with assets under ckpts/. Run prepare_tokens.py there to create compat_siglip/ before calling the adapter. This conversion handles the tokenizer merge representation used by the recorded runtime. It contains no learned weights. Check the resulting token IDs against reference_tokens.json and the run's actual class order.

The archived OTA-L configuration references dinov3_vits16_pretrain_lvd1689m-08c60483.pth as an initialization resource. Follow the archived configuration and strict checkpoint loading, rather than inferring an encoder filename from the detector's L suffix.

For historical DIOR acquisition helpers, set DIOR_TEST_ARCHIVE to the local test ZIP obtained through official dataset instructions. No benchmark download occurs during CPU replay.
