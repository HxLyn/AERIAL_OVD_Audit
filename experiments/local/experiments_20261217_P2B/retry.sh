set -euo pipefail
[[ $PWD == /opt/aerial-audit/LAE-DINO-clean/_p2b_20261217 ]]
grep 'ARMS_EXIT 1' logs/pipeline3
for s in 640 960; do
 grep -q 'Download failure.*Arial.ttf' logs/run$s
 [[ ! -e $s/steps.jsonl && ! -e $s/fit2/results.csv ]]
done
mkdir failed-font
mv logs started3 pipeline.pid failed-font/
mkdir logs
for s in 640 960; do
 mkdir failed-font/$s
 mv $s/fit2 $s/status3 failed-font/$s/
 f=$s/config/Ultralytics/Arial.ttf
 cp -n ../_p2a_20261217/$f $f
 echo "525979822591a3447cfc49d943d6f7683508e25543407871c0ed8fed05fd2bd9  $f" | sha256sum -c -
done
nohup bash pipeline3.sh > logs/pipeline3 2>&1 < /dev/null & echo $! > pipeline.pid
cat pipeline.pid
