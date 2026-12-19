set -eu
export CUDA_VISIBLE_DEVICES=$1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
shift
[ "$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 20000 ]
s=$1; shift
for k in "$@"; do python -u infer.py "$s" "$k"; done
