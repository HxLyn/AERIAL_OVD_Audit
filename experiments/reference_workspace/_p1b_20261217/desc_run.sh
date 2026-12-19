set -eu -o pipefail
gpu=$1; shift
export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$PWD/open_deps OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
status=logs/open_test${2:-$1}.state
trap 'echo "$(date -Is) FAILED line=$LINENO" >> "$status"' ERR
for u in "$@"; do
 echo "$(date -Is) INFERENCE $u" >> "$status"
 python -u open_desc.py test "$u" >logs/open_test$u.log 2>&1
 echo "$(date -Is) SCORE $u" >> "$status"
 (OMP_NUM_THREADS=6 python -u open_score.py test "$u" && python -u open_analysis.py "$u" && echo "$(date -Is) DONE $u" >> "$status" || echo "$(date -Is) FAILED SCORE $u" >> "$status") >logs/open_score$u.log 2>&1 &
done
wait
