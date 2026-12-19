from candidate import *
from concurrent.futures import ThreadPoolExecutor
import fcntl
def run(job):
 i,action,split,u,shard,smoke=job
 log=A/'logs'/f'{action}_{split}_{u}_{shard}_{smoke}_{time.time_ns()}.log'
 log.parent.mkdir(exist_ok=True)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',SHARD=str(shard))
 cmd=[sys.executable,'-u',str(A/'candidate.py'),action,split,str(u)]+(['smoke'] if smoke else [])
 print(now(),'START',job,flush=True)
 with log.open('x') as f:r=subprocess.run(cmd,cwd=A,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=14400)
 save(log.with_suffix('.run.json'),dict(at=now(),command=cmd,job=job,returncode=r.returncode,log=str(log)))
 assert r.returncode==0,str(log)
 print(now(),'DONE',job,flush=True)
def stage(action,split,smoke=False):
 parts=2 if action=='infer' and split=='test' else 1
 jobs=[(action,split,u,i,smoke) for i in range(parts) for u in SIDES]
 while True:
  stats=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  free=[k for k,m,p in (map(int,row.split(',')) for row in stats.splitlines()) if m>19000 and p<10]
  if action=='score':free=[0,1]
  if free:break
  time.sleep(20)
 def lane(it):
  for job in it:run(job)
 with ThreadPoolExecutor(len(free)) as ex:list(ex.map(lane,[[(gpu,*j) for j in jobs[i::len(free)]] for i,gpu in enumerate(free)]))
def merge(u):
 out=dest('test',u)
 if out.with_suffix('.ok').exists():return
 parts=[read(out.with_name(out.name+f'_part{i}.ok')) for i in [0,1]]
 gt=read(folder('test',u)/'val.json')
 covered=parts[0]['covered']+parts[1]['covered']
 assert [r[:2] for r in covered]==[[im['id'],im['file_name']] for im in gt['images']] and all(0<=r[2]<=300 for r in covered)
 target=out.with_suffix('.json')
 with target.open('xb') as f:
  for i,r in enumerate(parts):
   assert r['plan']==sha(A/'PLAN.json') and r['sha']==sha(r['prediction'])
   assert r['gt']==sha(folder('test',u)/'val.json')
   data=P(r['prediction']).read_bytes()
   assert data[:1]==b'[' and data[-1:]==b']'
   f.write(b'[' if i==0 else (b',' if data[1:-1] and any(r[2] for r in parts[0]['covered']) else b''))
   f.write(data[1:-1])
  f.write(b']')
 info=dict(parts[0])
 info.update(at=now(),covered=covered,sha=sha(target),prediction=str(target),input_hashes=parts[0]['input_hashes']+parts[1]['input_hashes'],parts=[p['sha'] for p in parts],seconds=[p['seconds'] for p in parts])
 save(out.with_suffix('.ok'),info)
if __name__=='__main__':
 handle=open(A/'controller.lock','a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  verify()
  if not (A/'dev_lock.json').exists():
   stage('infer','dev',True)
   stage('infer','dev')
   stage('score','dev')
   lock()
  stage('infer','test')
  for u in SIDES:merge(u)
  stage('score','test')
  summarize()
  save(A/'COMPLETE.json',dict(at=now(),result=sha(A/'candidate_results.json')))
 except BaseException as e:
  save(A/f'FAILURE_{time.time_ns()}.json',dict(at=now(),error=repr(e)));raise
