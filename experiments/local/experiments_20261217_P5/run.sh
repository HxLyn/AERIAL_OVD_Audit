set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
sha256sum -c design.sha256
date -Is
python -u study.py "$@"
date -Is
