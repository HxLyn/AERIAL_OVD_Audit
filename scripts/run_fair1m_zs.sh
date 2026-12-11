#!/usr/bin/env bash
# Reproduce the true LAE-1M zero-shot FAIR1M val dump and its AP.
# Required environment variables:
#   AERIAL_OVD_ROOT          project root (contains mmdetection_lae/ and weights/)
#   AERIAL_OVD_DATA          LAE-FOD data root (contains FAIR1M/)
#   AERIAL_OVD_BASE_CONFIG   generated zero-shot base config (see code/configs/README.md)
# Optional:
#   CUDA_VISIBLE_DEVICES     default 0
#   PYTHON                   default python
set -euo pipefail

if [[ -z "${AERIAL_OVD_ROOT:-}" || -z "${AERIAL_OVD_DATA:-}" || -z "${AERIAL_OVD_BASE_CONFIG:-}" ]]; then
  echo "Set AERIAL_OVD_ROOT, AERIAL_OVD_DATA and AERIAL_OVD_BASE_CONFIG first." >&2
  exit 2
fi

RELEASE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python}"
CFG="$RELEASE_ROOT/code/configs/fair_zs_lae1m_800.py"
"$PYTHON" "$RELEASE_ROOT/scripts/render_config.py"
CKPT="$AERIAL_OVD_ROOT/weights/lae_dino_swint_lae1m-28ca3a15.pth"
OUT="$AERIAL_OVD_ROOT/dumps/fair1m_zs_lae1m_800.pkl"
WORK="$AERIAL_OVD_ROOT/p0_evals/fair_zs_lae1m_800"
ANN="$AERIAL_OVD_DATA/FAIR1M/split_20261103/val.json"

mkdir -p "$WORK" "$AERIAL_OVD_ROOT/dumps"

cd "$AERIAL_OVD_ROOT/mmdetection_lae"
PYTHONPATH=. CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  "$PYTHON" tools/test.py "$CFG" "$CKPT" --work-dir "$WORK" --out "$OUT"

"$PYTHON" "$RELEASE_ROOT/code/tools/perclass_ap.py" \
  --ann "$ANN" --pkl "$OUT" --out "$WORK" --tag _fair1m_zs
