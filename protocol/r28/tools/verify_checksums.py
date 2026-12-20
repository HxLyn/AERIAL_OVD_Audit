from pathlib import Path
import hashlib, json
root=Path(__file__).resolve().parents[1]
entries=json.loads((root/'checksums.json').read_text(encoding='utf8'))
for name,expected in entries.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
print('PASS',len(entries),'immutable file checksums')
