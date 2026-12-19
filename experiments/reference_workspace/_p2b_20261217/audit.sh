set -euo pipefail
for job in ../_p2a_20261217 .; do
 (cd "$job"; sha256sum -c scripts3.sha256; sha256sum -c inputs.sha256; python - <<'PY'
from common import *
import yaml
m=check();z=read('finished.json');assert len(z['hashes'])==31
for f,h in z['hashes'].items():assert sha(f)==h,f
for s in gpus:
 d=A/str(s);v=read(d/'trained.json');assert sha(v['weights'])==v['sha']
 for u in scales:
  f=d/f'pred_{u}.json';q=read(f.with_suffix('.ok'));assert sha(f)==q['sha']==read(A/'stats'/f'y{s}_{u}.json')['sha'] and q['weights']==v['sha'] and len(q['coverage'])==4033
print(A,now(),'31 manifest files, two last checkpoints, six prediction hashes verified')
PY
 )
done
