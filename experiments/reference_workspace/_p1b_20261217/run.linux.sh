#!/bin/bash
set -eu -o pipefail
gpu=$1; shift
export CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
status=logs/test${gpu}.state
trap 'echo "$(date -Is) FAILURE line=$LINENO" >> "$status"' ERR
for u in "$@"; do
 echo "$(date -Is) INFERENCE $u" >> "$status"
 python -u itc.py test "$u" >logs/test$u.log 2>&1
 echo "$(date -Is) SCORE $u" >> "$status"
 OMP_NUM_THREADS=6 python -u score.py test "$u" >logs/score$u.log 2>&1
 echo "$(date -Is) DONE $u" >> "$status"
done
