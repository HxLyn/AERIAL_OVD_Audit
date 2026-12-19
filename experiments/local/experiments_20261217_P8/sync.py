"""Download only metadata, AP matrices and scripts. Verify the two manifests and replay."""
from pathlib import Path
import io,tarfile,subprocess,hashlib,sys,json,shlex,numpy as np
from datetime import datetime,timezone,timedelta
remote='/opt/aerial-audit/LAE-DINO-clean/_p8_20261217'
server=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','research@YOUR_SERVER']
r=Path(__file__).resolve().parent/'archive';r.mkdir(exist_ok=True)
models=['lft','zs','yolo','itc'];names='audit.json images.json lock.json lock.sha256 val_ap.npz test_ap.npz complete.json replay.json replay.log sequence.log prepare.log val_lft.log val_zs.log val_alt.log test0.log test1.log test3.log launch.sh go.sh PLAN.md base.py infer.py score.py replay.py'.split()
for s in ('val','test'):
 for u in (400,800):
  for k in models:
   names.extend([f'{s}/{u}/{k}.{ext}' for ext in ('ok','npz','py' if k in models[:2] else 'coverage')])
args=shlex.join(names)
cmd=f'cd {remote} && grep -q SUCCESS sequence.log && test -f replay.json && '
def get(extra):return subprocess.run(server+[cmd+extra],check=True,stdout=subprocess.PIPE).stdout
manifest=get('sha256sum '+args);hashes={row.split()[1]:row.split()[0] for row in manifest.decode().splitlines()};assert set(hashes)==set(names)
blob=get('tar czf - '+args)
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as f:
 assert sorted(f.getnames())==sorted(names)
 for n in names:
  assert f.getmember(n).isfile();b=f.extractfile(n).read();assert hashlib.sha256(b).hexdigest()==hashes[n]
  path=r/n;path.parent.mkdir(exist_ok=True,parents=True);assert not path.exists() or path.read_bytes()==b
  if not path.exists():path.write_bytes(b)
(r/'manifest.sha256').write_bytes(manifest)
def read(name):return json.loads((r/name).read_bytes())
lock=read('lock.json');final=read('complete.json');audit=read('audit.json');images=read('images.json');rep=read('replay.json')
assert final['lock']==hashes['lock.json']==(r/'lock.sha256').read_text().strip()=='6064f2648e210aaac542b86b9144ed095149362d8d44fe10db46bd31408d02f3'
for doc in (lock,final,audit):
 for name,h in doc['files'].items():
  short=name.replace(remote+'/','')
  if short in hashes:assert hashes[short]==h
for name in ['PLAN.md','base.py','infer.py','score.py','replay.py']:assert (r/name).read_bytes()==(r.parent/name).read_bytes()
assert not audit['flags'] and audit['groups']==[76,61]
for key in ['group','sha']:assert not {v[key] for v in images['val']}&{x[key] for x in images['test']}
assert all((x['dh']^y['dh']).bit_count()>4 for x in images['val'] for y in images['test'])
counts=0;maxerr=0;test_times=[];val_times=[]
for s,n in [('test',1610),('val',548)]:
 p=np.load(r/(s+'_ap.npz'));g=p['groups'];W=p['weights'];assert list(p['words'])==audit['words'];assert list(g)==[x['group'] for x in images[s]] and len(g)==n
 assert W.shape==(2001 if s=='test' else 1,n) and np.all(W[0]==1)
 if s=='test':
  vals,idx=np.unique(g,return_inverse=True);rng=np.random.default_rng(2026121708)
  for row in W[1:]:assert np.array_equal(row,np.bincount(rng.choice(len(vals),len(vals)),minlength=len(vals))[idx])
 for u in ('400','800'):
  for i,k in enumerate(models):
   v=f'{s}/{u}/{k}';ok=read(v+'.ok');a=np.load(r/(v+'.npz'));assert str(a['src'])==hashes[v+'.ok'] and str(a['weights'])==hashlib.sha256(W).hexdigest()
   assert np.array_equal(a['ap'],p[u][:,:,i],equal_nan=True) and ok['weight']==audit['weights'][i] and ok['script']==hashes['infer.py'] and ok['gt']==audit['files'][f'{remote}/{s}/{u}/val.json']
   (test_times if s=='test' else val_times).append(ok['finished'])
   for row,x in rep[v].items():
    y=np.array(x,float);z=p[u][int(row),:,i];np.testing.assert_allclose(y,z,rtol=0,atol=1e-8,equal_nan=True);maxerr=max(maxerr,np.nanmax(abs(y-z)));counts+=np.isfinite(y).sum()
assert max(val_times)<lock['time']<min(test_times)<=max(test_times)<final['time']
starts=[float(line.split()[0]) for name in ('test0.log','test1.log','test3.log') for line in (r/name).read_text(encoding='utf8',errors='replace').splitlines() if len(line.split())==4 and line.split()[1]=='test' and line.split()[2] in models and line.split()[0].replace('.','').isnumeric()]
assert len(starts)==4 and lock['time']<min(starts)
fmt=lambda t:datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
summary=dict(files=len(names),lock=fmt(lock['time']),first_test_start=fmt(min(starts)),last_inference=fmt(max(test_times)),completed=fmt(final['time']),replayed=int(counts),max_diff=float(maxerr),verified_weights=2000)
(r/'verified.json').write_text(json.dumps(summary,indent=2));print(summary)
