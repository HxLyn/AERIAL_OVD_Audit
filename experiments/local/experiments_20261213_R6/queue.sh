#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; A=$PWD; cd ../mmdetection_lae
export PATH=/opt/conda/envs/lae_torch2/bin:$PATH PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1,2,3
exec 9>"$A/queue.lock"; flock -n 9 || exit 33
echo $$ > "$A/queue.pid"; echo "$(date -Is) starting"; test -s "$A/train_manifest.json"
idle(){ while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 30;done; }
for t in d0s1 d1s1 d0s2 d1s2; do
 if [[ ! -e "$A/status/$t.done" ]]; then
  idle; test ! -e "$A/work/$t"; echo "$(date -Is) training $t"; echo running > "$A/status/$t"
  (set -x; python -m torch.distributed.launch --nproc_per_node=4 --master_port=29686 tools/train.py "$A/cfg/$t.py" --launcher pytorch --work-dir "$A/work/$t") > "$A/logs/$t" 2>&1 || { echo FAILED > "$A/status/$t";exit 1; }
  sha256sum "$A/work/$t/epoch_32.pth" "$A/cfg/$t.py" > "$A/status/$t.done"; echo completed > "$A/status/$t"
 fi
 if [[ ! -e "$A/status/$t.eval" ]]; then idle; bash "$A/eval.sh" "$t"; fi
 if [[ -e "$A/dior.ready" && ! -e "$A/status/ditest" ]]; then idle; bash "$A/di.sh" test || echo DIOR_failed; fi
done
echo "$(date -Is) GPU queue ended"
