set -eu
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
for t in $(seq 1 150); do
  if grep -q '^DONE' rematch.log; then
    for tag in d{0,1}s{1,2}_{800,1280}; do grep -q "$tag VERIFIED" logs/"$tag"; test -s area/"$tag".npz; done
    exec python -u bootstrap.py p4
  fi
  if grep -qs Traceback logs/*; then exit 1; fi
  sleep 6
done
exit 2
