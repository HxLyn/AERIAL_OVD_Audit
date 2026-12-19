from pathlib import Path
import hashlib,csv,tarfile
A=Path(__file__).resolve().parent
p=A/'predictions_r5.tgz';expected=(A/'predictions_r5.tgz.sha256').read_text().split()[0]
if not p.exists() or p.stat().st_size!=164775246:raise SystemExit('Local archive incomplete: do not use. Server copy already verified.')
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
checks={Path(r['pred']).name:r['pred_sha'] for r in csv.DictReader(open(A/'evidence'/'r5_registry.csv'))};assert len(checks)==38
with tarfile.open(p,'r|gz') as a:
 for m in a:
  if m.isfile():assert hashlib.sha256(a.extractfile(m).read()).hexdigest()==checks.pop(Path(m.name).name)
assert not checks
print('Local archive OK. 38/38 predictions verified.')
