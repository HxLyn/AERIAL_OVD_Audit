from pathlib import Path as P
import subprocess, shlex, sys, datetime
sys.stdout.reconfigure(encoding="utf-8")
HOST="research@YOUR_SERVER"
def remote(code,timeout=120):
    r=subprocess.run(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=15",HOST,"/opt/conda/envs/lae_torch2/bin/python -c "+shlex.quote(code)],capture_output=True,encoding="utf-8",errors="replace",timeout=timeout)
    if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    return r.stdout+r.stderr
if __name__=="__main__":
    p=P(sys.argv[1]);print(remote(p.read_text(encoding="utf-8"),timeout=300))
