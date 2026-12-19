#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/opt/conda/envs/lae_torch2/bin/python
A=_r5_20261213
for i in $(seq 1 120); do
 if [[ $(find "$A/status" -name '*.sha'|wc -l) == 38 && $(find "$A/bootstrap" -name '*.npz' ! -name 'draws*'|wc -l) == 39 ]];then break;fi
 sleep 4
done
date -Is
$PY "$A/audit.py" > "$A/logs/audit"
$PY "$A/summarize.py"
sha256sum -c "$A/inputs.sha" > "$A/logs/inputs_check"
sha256sum -c "$A/canvas.sha" > "$A/logs/canvas_check"
sha256sum mmdetection_lae/mmdet/models/{detectors/lae_dino.py,dense_heads/lae_dino_head.py,language_models/bert.py} ../LAE-DINO/weights/bert-base-uncased/vocab.txt > "$A/code.sha"
cd "$A"
sha256sum -c status/*.sha > logs/hash_check
wc -l logs/{audit,watch,boot,extra,inputs_check,hash_check,canvas_check}
date -Is
files=(stats bootstrap strata tables logs status cfg *.py *.csv *.json *.sha draws.npz ap.cpp p0.sh finish.sh queue.txt early.txt)
tar --exclude='logs/audit_pre' --exclude='logs/finish' --exclude='*.pyc' --exclude='__pycache__' -czf evidence_r5.tgz "${files[@]}"
sha256sum evidence_r5.tgz > evidence_r5.tgz.sha256
echo 'evidence ready';date -Is
tar -cf - raw | gzip -1 > predictions_r5.tgz
sha256sum predictions_r5.tgz > predictions_r5.tgz.sha256
echo 'backup ready';date -Is
