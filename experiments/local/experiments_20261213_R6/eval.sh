#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; A=$PWD; cd ../mmdetection_lae
export PATH=/opt/conda/envs/lae_torch2/bin:$PATH PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
t=$1; echo "$(date -Is) evaluation $t";pids=()
for pair in 0:1280 1:800 2:640; do
 side=${pair#*:}; tag=${t}_${side}; [[ -e "$A/status/$tag.sha" ]] && continue
 (set -ex;date -Is;export CUDA_VISIBLE_DEVICES=${pair%:*};python tools/test.py "$A/cfg/$tag.py" "$A/work/$t/epoch_32.pth" --out "$A/raw/$tag.pkl" --work-dir "$A/work/$tag";sha256sum "$A/raw/$tag.pkl" "$A/cfg/$tag.py" > "$A/status/$tag.sha";date -Is) > "$A/logs/$tag" 2>&1 </dev/null & pids+=($!)
done
rc=0;for pid in "${pids[@]}";do wait "$pid" || rc=1;done; [[ $rc == 0 ]] || exit 1
cd "$A";touch "status/$t.eval"
(nohup bash -ec 'python analyze.py "$1"; OMP_NUM_THREADS=10 python stratify.py new "$1"; date -Is >status/"$1".stats' _ "$t" 9>&- </dev/null >"logs/$t.stats" 2>&1 &)
if [[ "$t" == d0s1 && -e dival.ready && ! -e status/dival ]]; then bash di.sh val || echo DIOR_val_failed; fi
