set -e
export PYTHONPATH=$PWD/deps:$PWD/YOLO-World-master OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=~/anaconda3/envs/yolo-world/bin/python
for i in $(seq 1 90); do
 if [ -f evidence.tgz ]; then break; fi
 if ls FAILURE*.json >/dev/null 2>&1; then cat FAILURE*.json; exit 1; fi
 sleep 10
done
$py -u server_recheck.py >independent_check.log 2>&1
sha256sum summary.json class_ap.csv decisions.csv independent_check.log >independent.sha256
tar czf checked_summary.tgz summary.json class_ap.csv independent_check.log independent.sha256
sha256sum checked_summary.tgz

