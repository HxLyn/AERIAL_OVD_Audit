set -euo pipefail
mkdir logs2
sha256sum setup3.py train2.py common.py pipeline3.sh export.py evaluate3.py > scripts3.sha256
{ date -Is; nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv; df -h .; } > logs2/preflight
python - <<'PY'
from common import *
for line in (A/'scripts3.sha256').read_text().splitlines():
    f=line.split()[-1];assert (A/f).read_text().rstrip()==(A.parent/'_p2a_20261217'/f).read_text().rstrip().replace('20261030','20261031'),f
PY
python -u common.py | tee logs/data
python - <<'PY'
from common import *
a=read(A.parent/'_p2a_20261217/inputs.json');b=check();assert a['params'].pop('seed')==20261030 and b['params'].pop('seed')==20261031
for k in 'params predict scales support names gpus versions parent_overlap'.split():assert a[k]==b[k],k
for f,h in a['files'].items():
    if '_p2a_' not in f:assert b['files'][f]==h
PY
nohup bash pipeline3.sh > logs/pipeline3 2>&1 < /dev/null & echo $! > pipeline.pid
cat pipeline.pid
