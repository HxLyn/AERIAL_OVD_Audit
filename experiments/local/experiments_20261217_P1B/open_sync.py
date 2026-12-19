"""Retrieve only bounded P1B outputs; preserve earlier snapshots when unchanged."""
import subprocess,tarfile,io,hashlib,sys,json
from pathlib import Path as P
root='/opt/aerial-audit/LAE-DINO-clean/_p1b_20261217';ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=25','research@YOUR_SERVER'];dest=P('results')
files=['open_overlap.json','open_meta.json','open_inputs.json','logs/open_real_smoke','logs/open_dev','dev/openrsd.lock.json','dev/openrsd.lock.sha256']
for u in (800,560,400):
 for split in ['dev']+(['test'] if str(u) in sys.argv[1:] else []):
  files.extend(f'{split}/openrsd{u}.{s}' for s in ('ok','score.npz','score.json'))
  if split=='test':files.extend([f'test/open_analysis{u}.json',f'logs/open_test{u}.log',f'logs/open_score{u}.log'])
if 'final' in sys.argv:files+=['open_final.sha256','logs/open_finish','logs/open_test400.state','logs/open_test560.state','logs/open_test800.state']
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
assert sha(dest/'dev/openrsd.lock.json')==(dest/'dev/openrsd.lock.sha256').read_text()
for p in dest.glob('*/openrsd*.score.json'):
 a=json.loads(p.read_bytes());ok=json.loads(p.with_name(a['tag']+'.ok').read_bytes());assert sha(p.with_suffix('.npz'))==a['npz'];assert ok['sha']==a['pred'] and ok['boxes']==a['boxes']<=a['images']*300 and a['weighted_err']<1e-8;print(p,a['mean'],a['weighted_err'])

