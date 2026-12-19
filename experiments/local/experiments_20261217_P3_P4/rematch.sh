set -eu
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
printf '%s\n' d{0,1}s{1,2}_{800,1280} | xargs -P 3 -n 1 bash -c 'python -u rematch.py "$0" > logs/"$0" 2>&1'
echo DONE
