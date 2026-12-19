set -eu -o pipefail
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=$PWD/open_deps
trap 'echo "$(date -Is) FAILED line=$LINENO"' ERR
python -u openrsd.py dev
OMP_NUM_THREADS=5 python -u open_score.py dev 800 560 400
python -u open_choose.py
sha256sum dev/openrsd.lock.json
echo COMPLETE
