set -eu
for u in 400 560 800; do
 while ! grep -q "DONE $u" logs/open_test???.state; do
  if grep -q FAILED logs/open_test???.state; then echo "Pipeline stopped"; exit 1;fi
  sleep 10
 done
done
sha256sum OPEN_DESCRIPTIVE.md open_desc.py desc_run.linux.sh desc_finish.linux.sh open_overlap.json open_overlap.py OPEN_PLAN.md openrsd.py check_open.py extract_open.py open_inputs.json open_meta.json weights/open* open_choose.py open_analysis.py open_score.py open_*.linux.sh dev/openrsd* test/openrsd* test/open_analysis*.json > open_final.sha256
sha256sum -c --quiet open_final.sha256
sha256sum open_final.sha256;date -Is;echo COMPLETE
