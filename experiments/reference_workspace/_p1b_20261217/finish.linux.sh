set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for u in 400 560 800; do
 while ! grep -q "DONE $u" logs/test*.state; do
  if grep -q FAILURE logs/test*.state; then echo "Pipeline stopped, check logs";exit 1;fi
  sleep 12
 done
 python -u analyzeB.py "$u"
done
sha256sum PLAN.md itc.py chooseB.py analyzeB.py score.py run.linux.sh dev/itc* test/itc* test/analysis*.json > final.sha256
sha256sum final.sha256; date -Is; echo COMPLETE
