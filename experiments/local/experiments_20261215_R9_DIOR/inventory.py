from pathlib import Path
import json,hashlib,datetime
A=Path('/opt/aerial-audit/LAE-DINO-clean/_r6_20261213');m=A/'meta';c=m/'chunks';n=3528597945;w=16777216
sha=lambda b:hashlib.sha256(b).hexdigest()
expected={str(i):min(w,n-i) for i in range(0,n,w)};files={p.name:p.stat().st_size for p in c.iterdir() if p.is_file()};good=[i for i,v in expected.items() if files.get(i)==v];bad=[i for i in expected if i in files and i not in good];missing=[i for i in expected if i not in files]; part=m/'test.part';diff=[];checked=0;hashes={}
with part.open('rb') as f:
 for i in good:
  b=(c/i).read_bytes();hashes[i]=sha(b);f.seek(int(i));s=f.read(len(b));checked+=len(s)
  if s!=b[:len(s)]:diff.append(i)
txt=(m/'test.txt').read_bytes();names=txt.decode().split();t=json.loads((A/'ditest.json').read_bytes()); dev=json.loads((A/'di_audit.json').read_bytes());
print(json.dumps(dict(checked=datetime.datetime.now().astimezone().isoformat(),target_bytes=n,block_size=w,expected_blocks=len(expected),found=len(files),size_ok=len(good),size_ok_bytes=sum(files[i] for i in good),missing_count=len(missing),missing_offsets=list(map(int,missing)),bad_size_offsets=bad,unexpected=list(set(files)-set(expected)),bytes_needed=n-sum(files[i] for i in good),part_bytes=part.stat().st_size,part_overlap_bytes=checked,part_mismatch_offsets=diff,archive_exists=(m/'test.zip').exists(),ready=(A/'ditest.ready').exists(),ids_sha256=sha(txt),unique_ids=len(set(names)),image_list_matches=sorted(n+'.jpg' for n in names)==sorted(x['file_name'] for x in t['images']),counts=dev['counts'],non800=sum((x['width'],x['height'])!=(800,800) for x in t['images']),gt=len(t['annotations']),categories=t['categories'],local_block_hashes_unverified=hashes),indent=2))
