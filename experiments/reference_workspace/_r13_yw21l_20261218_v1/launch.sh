set -e
export PYTHONPATH=$PWD/deps:$PWD/YOLO-World-master OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=~/anaconda3/envs/yolo-world/bin/python
for i in $(seq 1 210); do
 if [ -f ckpts/l_stage2-b3e3dc3f.pth ]; then break; fi
 if grep -qE 'RuntimeError|AssertionError' download.log; then tail -10 download.log; exit 3; fi
 sleep 10
done
echo 'b3e3dc3fdc654b72dd35dcb4743fe4670718f510798729a057fa457fda4a83f6  ckpts/l_stage2-b3e3dc3f.pth' | sha256sum -c -
$py -u freeze.py
$py -u controller.py >controller.log 2>&1
sha256sum paired_ap.npz candidate_results.json PLAN.json dev_lock.json >evidence.sha256
tar czf evidence.tgz evidence.sha256 *.py *.log *.json *.sha256 logs smoke dev/*.ok dev/*.score.json test/yw400.ok test/yw800.ok test/*.score.json paired_ap.npz YOLO-World-master/yolo_world/models/detectors/yolo_world.py
sha256sum evidence.tgz
