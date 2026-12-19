"""Retrieve only bounded P1B outputs; preserve earlier snapshots when unchanged."""
import subprocess,tarfile,io,hashlib,sys,json
from pathlib import Path as P
root='/opt/aerial-audit/LAE-DINO-clean/_p1b_20261217';ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=25','research@YOUR_SERVER'];dest=P('results')
files=['public_files.json','hf.json','logs/open_smoke2','logs/decision1','logs/dev1','dev/itc.lock.json','dev/itc.lock.sha256','logs/score1','logs/e2cnn_install']
for u in (800,560,400):
 for split in ['dev']+(['test'] if str(u) in sys.argv[1:] else []):
  files.extend(f'{split}/itc{u}.{s}' for s in ('ok','score.npz','score.json'))
  files += [f'../_p1_20261217/{split}/{k}{u}.score.json' for k in ('lft','zs','yolo')]
  if split=='test':files.extend([f'test/analysis{u}.json',f'logs/test{u}.log',f'logs/score{u}.log'])
if 'final' in sys.argv:files+=['final.sha256','logs/finish','logs/test1.state','logs/test3.state']
cmd=f'cd {root} && tar -cf - '+ ' '.join(files)
buf=subprocess.check_output(ssh+[cmd]);count=0
with tarfile.open(fileobj=io.BytesIO(buf)) as t:
 for m in t:
  n=m.name;assert m.isfile() and n in [f.removeprefix('../') for f in files]
  p=dest/n;data=t.extractfile(m).read();p.parent.mkdir(exist_ok=True,parents=True)
  if p.exists():assert p.read_bytes()==data,p
  else:p.write_bytes(data)
  count+=1
assert count==len(files);print('fetched',count)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(dest/'dev/itc.lock.json')==(dest/'dev/itc.lock.sha256').read_text()
for p in dest.glob('*/itc*.score.json'):
 a=json.loads(p.read_bytes());ok=json.loads(p.with_name(a['tag']+'.ok').read_bytes());assert sha(p.with_suffix('.npz'))==a['npz'];assert ok['sha']==a['pred'] and ok['boxes']==a['boxes']==a['images']*300 and a['weighted_err']<1e-8;print(p,a['mean'],a['weighted_err'])
