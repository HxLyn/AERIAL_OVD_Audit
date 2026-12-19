import subprocess,hashlib
from pathlib import Path
code='''from chooseB import *
import io
p={}
for u in scales:
 for s in ['dev','test']:
  p[s+str(u)]=load(s,u)[:(1 if s=='dev' else 2001)]
b=io.BytesIO();np.savez_compressed(b,**p,words=words);sys.stdout.buffer.write(b.getvalue())'''
z=subprocess.run(['ssh','-o','BatchMode=yes','research@YOUR_SERVER','cd /opt/aerial-audit/LAE-DINO-clean/_p1b_20261217 && /opt/conda/envs/lae_torch2/bin/python -'],input=code.encode(),stdout=subprocess.PIPE,check=True).stdout
assert z.startswith(b'PK');Path('paired.npz').write_bytes(z);print(len(z),hashlib.sha256(z).hexdigest())
