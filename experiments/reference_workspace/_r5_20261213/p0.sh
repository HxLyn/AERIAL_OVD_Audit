#!/bin/bash
set -eu
R=$PWD; A=$R/_r5_20261213
export CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/opt/conda/envs/lae_torch2/bin/python
cd "$R/mmdetection_lae"
d=$(( $1 % 2 )); recipe=base; if ((d)); then recipe=scale1024; fi
if (($1<2)); then queue='2:1280 1:640 1:1280'; else queue='2:800 2:640 1:800'; fi
for job in $queue; do
 s=${job%:*}; side=${job#*:}; tag=d${d}s${s}_$side; base=32; suffix=20261030; if ((s==2)); then base=s2; suffix=s2_20261106; fi
 src=$R/p0_evals/cfg_curve_d${d}_${base}_t640.py; cfg=$A/cfg/$tag.py; ck=$R/work_dirs/dota_${recipe}_32ep_gdino_$suffix/s0/epoch_32.pth
 if [[ -f $A/raw/$tag.pkl ]]; then continue; fi
 echo "$(date -Is) $tag"; echo running > $A/status/$tag
 rc=0
 ( set -x; sha256sum "$src"; $PY tools/make_test_scale_cfg.py --base "$src" --scale "$side" --out "$cfg" && $PY tools/test.py "$cfg" "$ck" --out "$A/raw/$tag.pkl" --work-dir "$A/work/$tag" && sha256sum "$A/raw/$tag.pkl" "$cfg" > "$A/status/$tag.sha" ) > "$A/logs/$tag.log" 2>&1 || rc=$?
 echo "$rc" > $A/status/$tag; echo "$(date -Is) $tag $rc"
done
