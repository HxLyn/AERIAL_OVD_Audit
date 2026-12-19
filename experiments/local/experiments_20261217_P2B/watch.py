import sys,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
check='''
date -Is
for s in 640 960; do echo "y$s"; tail -1 $s/status3; tail -1 $s/steps.jsonl; done
tail -2 logs/pipeline3 | cut -c1-100
if grep -q COMPLETE logs/pipeline3 && [[ -s finished.json ]]; then echo FINISHED; elif grep -qE 'EXIT [1-9]' 640/status3 960/status3 || ! kill -0 "$(cat pipeline.pid)" 2>/dev/null; then echo FAILED; else echo ALIVE; fi
'''
start=time.monotonic();limit=60*float(sys.argv[1]);tries=0
while True:
    try:r=subprocess.run([sys.executable,'p2.py','stdin'],input=check.encode(),capture_output=True,timeout=45,cwd=root)
    except subprocess.TimeoutExpired:r=None
    if r is None or r.returncode:
        tries+=1
        if tries>4:sys.exit('connection unavailable')
    else:
        tries=0;msg=r.stdout.decode('utf-8','replace').strip();print(msg,flush=True)
        if msg.endswith('FINISHED'):sys.exit(0)
        if not msg.endswith('ALIVE'):sys.exit(2)
    left=limit-(time.monotonic()-start)
    if left<1:sys.exit(3)
    time.sleep(min(180,left))
