from pathlib import Path
import subprocess,concurrent.futures as cf,time,hashlib,os
p=Path('ckpts');p.mkdir(exist_ok=True)
name='l_stage2-b3e3dc3f.pth'
total=441517219; h='b3e3dc3fdc654b72dd35dcb4743fe4670718f510798729a057fa457fda4a83f6'
base='https://huggingface.co/wondervictor/YOLO-World-V2.1/resolve/main/'+name
if (p/name).exists():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h
 raise SystemExit
part=p/(name+'.part')
start=part.stat().st_size if part.exists() else 0
step=16*1024*1024
def get(a):
 end=min(total,a+step)
 f=p/f'range{a}'
 for trial in range(6):
  got=f.stat().st_size if f.exists() else 0
  if got==end-a:return f
  assert got<end-a
  cmd=['curl','-fsSL','--connect-timeout','12','--max-time','165','--max-filesize',str(end-a-got),'-r',f'{a+got}-{end-1}',base+('?download=true' if trial%2==0 else ''),'-o',str(f)+'.tmp','-w','%{http_code}']
  r=subprocess.run(cmd,capture_output=True)
  tmp=Path(str(f)+'.tmp')
  if r.stdout==b'206' and tmp.exists() and tmp.stat().st_size<=end-a-got:
   with f.open('ab') as out:out.write(tmp.read_bytes())
   print(a,f.stat().st_size,flush=True)
   if f.stat().st_size==end-a:return f
  else:
   print(a,trial,r.stdout,r.stderr[:80],flush=True);time.sleep(3+trial)
 raise RuntimeError(a)
with cf.ThreadPoolExecutor(6) as ex:files=list(ex.map(get,range(start,total,step)))
data=(part.read_bytes() if start else b'')+b''.join(f.read_bytes() for f in files)
print(len(data),hashlib.sha256(data).hexdigest(),flush=True)
assert len(data)==total and hashlib.sha256(data).hexdigest()==h
(p/name).write_bytes(data)
