from split import *
import subprocess,concurrent.futures as cf,time,zipfile
os.chdir(A/'meta');url=Path(os.environ['DIOR_TEST_ARCHIVE']).expanduser().resolve().as_uri()
n=3528597945;w=16777216;target='9a91b6eb8af70fd1c8052564f4bd504c26b8be14d587fa1fddd1e741a43cf4c7';p=Path('test.zip');chunks=Path('chunks');chunks.mkdir(exist_ok=True)
def get(i):
 b=min(n,i+w);q=chunks/str(i)
 if q.exists() and q.stat().st_size==b-i:return q
 for _ in range(4):
  v=subprocess.run(['curl','-fsSL','--max-time','1300','--max-filesize',str(b-i),'-r',f'{i}-{b-1}',url,'-o',str(q)])
  if not v.returncode and q.stat().st_size==b-i: print(time.ctime(),i,sha(q),flush=True);return q
  time.sleep(8)
 raise RuntimeError(i)
if not p.is_file():
 import shutil
 shutil.copyfile(Path(os.environ['DIOR_TEST_ARCHIVE']).expanduser(),p)
if not p.is_file():
 get(0)
 with cf.ThreadPoolExecutor(2) as pool,open('test.part','wb') as out:
  for q in pool.map(get,range(0,n,w)):out.write(q.read_bytes())
 assert sha('test.part')==target;Path('test.part').rename(p)
assert sha(p)==target
folder=A/'dior_images';folder.mkdir(exist_ok=True);expected={i+'.jpg' for i in Path('test.txt').read_text().split()}
with zipfile.ZipFile(p) as z:
 for i in z.infolist():
  if i.is_dir():continue
  name=Path(i.filename).name;assert name in expected and 0<i.file_size<5000000;expected.remove(name);(folder/name).write_bytes(z.read(i))
assert not expected;print('verified',target,flush=True);(A/'dior.downloaded').write_text(target)
