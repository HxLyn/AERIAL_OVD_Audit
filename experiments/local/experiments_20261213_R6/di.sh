set -eu
cd "$(dirname "$0")"; A=$PWD; export PYTHONPATH=.:$A OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
PY=/opt/conda/envs/lae/bin/python
[[ -f di_audit.json && -f di${1}.ready ]]; if [[ ! -f di${1}.aligned ]];then python3 align.py "$1";fi; cd ../mmdetection_lae
pids=(); for g in 0 1 2 3; do
 side=800; if ((g%2)); then side=1280; fi; tag=di${1}$((g/2))_$side
 (set -ex; date -Is; export CUDA_VISIBLE_DEVICES=$g; $PY tools/test.py "$A/cfg/$tag.py" /opt/aerial-audit/LAE-DINO-clean/weights/lae_dino_swint_lae1m-28ca3a15.pth --work-dir "$A/work/$tag"; sha256sum "$A/raw/$tag.pkl" "$A/cfg/$tag.py" > "$A/status/$tag.sha"; date -Is) > "$A/logs/$tag" 2>&1 </dev/null & pids+=($!)
done
rc=0;for pid in "${pids[@]}"; do wait "$pid" || rc=1;done; echo $rc > "$A/status/di$1";if [[ $rc == 0 ]]; then (cd "$A"; nohup /opt/conda/envs/lae_torch2/bin/python analyze.py di$1 9>&- >logs/di$1.stats 2>&1 </dev/null &); fi;exit $rc
