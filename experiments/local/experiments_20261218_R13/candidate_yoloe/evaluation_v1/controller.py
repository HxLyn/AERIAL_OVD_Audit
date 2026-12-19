from candidate import *
import fcntl
PY='/opt/conda/envs/lae_torch2/bin/python'
def run(action,*args):
 log=A/'logs'/f'{action}_{"_".join(args)}_{time.time_ns()}.log';log.parent.mkdir(exist_ok=True)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
 cmd=[PY,'-u',str(A/'candidate.py'),action,*args]
 print(now(),'START',action,args,flush=True)
 with log.open('x') as f:r=subprocess.run(cmd,cwd=A,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=14400)
 save(log.with_suffix('.run.json'),dict(at=now(),command=cmd,returncode=r.returncode,log=str(log)))
 assert r.returncode==0,str(log)
 print(now(),'DONE',action,args,flush=True)
if __name__=='__main__':
 handle=open(A/'controller.lock','a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 try:
  verify();start=time.monotonic()
  print(now(),'QUEUED_GPU3_AFTER_GEOMETRY_ITC',flush=True)
  while True:
   done=(G/'test/itc_lowres800.ok').exists() or bool(list(G.glob('FAILURE*')))
   free=int(subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=memory.free','--format=csv,noheader,nounits']))
   if done and free>=19000:break
   assert time.monotonic()-start<43200,'GPU wait exceeded12h'
   time.sleep(30)
  for u in SIDES:run('infer','dev',str(u),'smoke')
  for u in SIDES:run('infer','dev',str(u));run('score','dev',str(u))
  lock()
  for u in SIDES:run('infer','test',str(u));run('score','test',str(u))
  summarize()
  save(A/'COMPLETE.json',dict(at=now(),result=sha(A/'candidate_results.json')))
 except BaseException as e:
  save(A/f'FAILURE_{time.time_ns()}.json',dict(at=now(),error=repr(e)));raise
