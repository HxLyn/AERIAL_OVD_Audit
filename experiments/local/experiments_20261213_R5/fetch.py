"""Fetch only R5 outputs, check server digest and compare with per-file hashes."""
from pathlib import Path
import sys, subprocess,tarfile,hashlib,csv,io,json
A=Path(__file__).resolve().parent;remote='research@YOUR_SERVER:/opt/aerial-audit/LAE-DINO-clean/_r5_20261213/'
for item in sys.argv[1:]:
 assert item in ['evidence','predictions']
 fn=item+'_r5.tgz';p=A/fn
 subprocess.run(['scp',remote+fn+'.sha256',str(A)],check=True)
 expected=(A/(fn+'.sha256')).read_text().split()[0]
 if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
  subprocess.run(['scp',remote+fn,str(A)],check=True)
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
 with tarfile.open(p,'r:gz') as tf:
  if item=='evidence':
   root=A/item;root.mkdir(exist_ok=True)
   for m in tf:
    assert (m.isfile() or m.isdir()) and (root/m.name).resolve().is_relative_to(root.resolve());tf.extract(m,root,filter='data')
   rows=list(csv.DictReader(open(root/'r5_registry.csv')));assert len(rows)==38
   for r in rows:
    assert hashlib.sha256((root/'cfg'/Path(r['cfg']).name).read_bytes()).hexdigest()==r['cfg_sha']
    assert r['pred_sha']==json.loads((root/'stats'/(r['tag']+'.json')).read_text())['sha']
  else:
   checks={Path(r['pred']).name:r['pred_sha'] for r in csv.DictReader(open(A/'evidence'/'r5_registry.csv'))};assert len(checks)==38
   for m in tf:
    if m.isfile():assert hashlib.sha256(tf.extractfile(m).read()).hexdigest()==checks.pop(Path(m.name).name)
   assert not checks
 print(item,expected,p.stat().st_size,'verified')
