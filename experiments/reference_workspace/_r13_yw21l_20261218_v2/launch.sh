set -e
export PYTHONPATH=$PWD/deps:$PWD/YOLO-World-master OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=~/anaconda3/envs/yolo-world/bin/python
$py -u freeze.py
$py -u controller.py >controller.log 2>&1
sha256sum paired_ap.npz candidate_results.json PLAN.json dev_lock.json >evidence.sha256
tar czf evidence.tgz evidence.sha256 *.py *.log *.json *.sha256 logs smoke dev/*.ok dev/*.score.json test/yw400.ok test/yw800.ok test/*.score.json paired_ap.npz
sha256sum evidence.tgz
