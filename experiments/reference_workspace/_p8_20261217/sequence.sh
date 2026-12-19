set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 MKL_NUM_THREADS=1
exec 9>job.lock
flock -n 9
trap 'echo "$(date -Is) FAIL line $LINENO"' ERR
waitforfiles(){
 for i in $(seq 1 240); do
  if [ "$(find "$1" -name '*.ok' | wc -l)" = 8 ]; then return 0; fi
  sleep 5
 done
 return 1
}
if [ ! -f lock.sha256 ]; then
 waitforfiles val
 python -u score.py val
fi
sha256sum lock.json
pids=()
for job in '0 test lft' '1 test zs' '3 test itc yolo'; do
 set -- $job
 bash launch.sh "$@" >>"test$1.log" 2>&1 & pids+=("$!")
done
for id in "${pids[@]}"; do wait "$id"; done
waitforfiles test
python -u score.py test
echo "$(date -Is) SUCCESS"
