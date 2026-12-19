from pathlib import Path
import hashlib,json,csv,time,concurrent.futures as cf, subprocess,zipfile,re,os
from datetime import datetime
meta=Path('../_r6_20261213/meta');inv=json.load(open('inventory.json'));D=json.load(open('design.json'));chunks=Path('chunks');chunks.mkdir(exist_ok=True)
N=inv['target_bytes'];size=inv['block_size'];url=Path(os.environ['DIOR_TEST_ARCHIVE']).expanduser().resolve().as_uri()
def log(*x):print(datetime.now().astimezone().isoformat(),*x,flush=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(meta/'test.txt')==D['test_ids_sha256']
def fetch(i):
    b=min(i+size,N);dst=chunks/str(i); h=inv['local_block_hashes_unverified'].get(str(i))
    if h:
        p=meta/'chunks'/str(i);assert sha(p)==h;return p
    if dst.is_file() and dst.stat().st_size==b-i:return dst
    tmp=chunks/f'{i}.part'; hdr=chunks/f'{i}.hdr'
    local_file=Path(os.environ['DIOR_TEST_ARCHIVE']).expanduser()
    with local_file.open('rb') as source:
        source.seek(i);data=source.read(b-i)
    assert len(data)==b-i
    tmp.write_bytes(data);tmp.replace(dst);return dst
    # Original HTTP retry implementation is retained below for execution provenance.
    for t in range(5):
        host=None
        rc=subprocess.run(['curl','--proto','=https','-sfSL','--connect-timeout','20','--max-time','900','--speed-limit','1024','--speed-time','90','--max-filesize',str(b-i),'-r',f'{i}-{b-1}','-D',str(hdr),'-o',str(tmp),url]).returncode
        ranges=re.findall('^content-range: *bytes ([^\\r\\n]+)',hdr.read_text(errors='replace'),re.I|re.M) if hdr.exists() else []
        if hdr.exists():hdr.write_text(str(ranges))
        if rc==0 and ranges and ranges[-1].strip()==f'{i}-{b-1}/{N}' and tmp.stat().st_size==b-i:
            tmp.replace(dst);log('OK',i,b-i,sha(dst));return dst
        log('retry',i,rc,ranges);time.sleep(5+3*t)
    return None
with cf.ThreadPoolExecutor(3) as pool:files=list(pool.map(fetch,range(0,N,size)))
assert all(files), 'incomplete: rerun only missing blocks'
h=hashlib.sha256();archive=Path('test.zip')
with archive.open('wb') as out:
    for p in files:
        buf=p.read_bytes();out.write(buf);h.update(buf)
assert h.hexdigest()==D['test_zip_sha256_from_R6'] and archive.stat().st_size==N
names={x+'.jpg' for x in (meta/'test.txt').read_text().split()};folder=Path('images');folder.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    for m in z.infolist():
        if m.is_dir():continue
        n=Path(m.filename).name;assert n in names and 0<m.file_size<5000000;names.remove(n);(folder/n).write_bytes(z.read(m))
assert not names;Path('archive.ok').write_text(h.hexdigest());log('archive verified',h.hexdigest())
