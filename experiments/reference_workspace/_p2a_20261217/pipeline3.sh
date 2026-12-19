#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/opt/conda/envs/lae_torch2/bin:$PATH PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=20261030
export YOLO_AUTOINSTALL=false YOLO_OFFLINE=true HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 9>launch.lock
flock -n 9 || exit 21
[[ ! -f started3 ]]
sha256sum -c scripts3.sha256; sha256sum -c inputs.sha256
for g in 0 2; do
  [[ $(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits) -ge 22000 ]]
  [[ $(nvidia-smi -i "$g" --query-gpu=utilization.gpu --format=csv,noheader,nounits) -lt 5 ]]
done
date -Is >started3
arm(){
 side=$1; g=$2
 export CUDA_VISIBLE_DEVICES="$g" YOLO_CONFIG_DIR="$PWD/$side/config" CUDA_DEVICE_ORDER=PCI_BUS_ID
 trap 'rc=$?;echo "$(date -Is) EXIT $rc" >> "$side/status3"' EXIT
 echo "$(date -Is) SETUP GPU $g" > "$side/status3"
 python -u setup3.py "$side"
 echo "$(date -Is) TRAIN" >> "$side/status3"
 python -u train2.py "$side"
 echo "$(date -Is) TRAIN_DONE_EXPORT" >> "$side/status3"
 python -u export.py "$side"
 echo "$(date -Is) EXPORT_DONE" >> "$side/status3"
}
arm 640 0 >logs/run640 2>&1 & a=$!
arm 960 2 >logs/run960 2>&1 & b=$!
echo "$(date -Is) 640:$a 960:$b";rc=0
wait "$a" || rc=1
wait "$b" || rc=1
echo "$(date -Is) ARMS_EXIT $rc"
if [[ $rc != 0 ]]; then exit "$rc"; fi
sha256sum -c scripts3.sha256
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6
echo "$(date -Is) SCORING"
python -u evaluate3.py
test -s finished.json
echo "$(date -Is) COMPLETE"
