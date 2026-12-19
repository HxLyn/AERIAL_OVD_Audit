from prompt import *
import concurrent.futures as cf
def runone(k,gpu,split,smoke=False):
    for mode in MODES:
        free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        assert free>=19000,(gpu,free)
        log=A/'logs'/f'{split}_{k}_{mode}_{smoke}_{time.time_ns()}.log';log.parent.mkdir(exist_ok=True)
        py=PY_DINO if k in ['lft','zs'] else PY_OTHER
        cmd=[py,'-u',str(A/'prompt.py'),'infer',split,k,mode]+(['smoke'] if smoke else [])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            PYTHONPATH=str(C/'mmdetection_lae')+os.pathsep+str(R))
        print(now(),'START',split,k,mode,smoke,flush=True)
        with log.open('x') as f:r=subprocess.run(cmd,cwd=A,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=14400)
        save(log.with_suffix('.run.json'),dict(at=now(),command=cmd,returncode=r.returncode,gpu=gpu))
        assert r.returncode==0,str(log)
        print(now(),'DONE',split,k,mode,smoke,flush=True)
def inferall(split,smoke=False):
    with cf.ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(runone,k,g,split,smoke) for g,k in enumerate(MODELS)]
        for f in futures:f.result()
def scoreall(split):
    def one(task):
        k,mode=task;log=A/'logs'/f'score_{split}_{k}_{mode}_{time.time_ns()}.log'
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
        with log.open('x') as f:subprocess.run([PY_OTHER,'-u',str(A/'prompt.py'),'score',split,k,mode],cwd=A,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(one,itertools.product(MODELS,MODES)))
if __name__=='__main__':
    import fcntl
    os.chdir(A);handle=open('controller.lock','a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        verify_plan();prior=C/'_r13_20261218_v3';start=time.monotonic()
        print(now(),'QUEUED_AFTER_GEOMETRY_RESOURCE_USE',flush=True)
        while not (prior/'COMPLETE.json').exists() and not list(prior.glob('FAILURE*')):
            assert time.monotonic()-start<43200,'resource wait exceeded12h'
            time.sleep(30)
        # Terminal predecessor alone does not guarantee its subprocesses exited.
        while True:
            free=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
            if all(int(x)>=19000 for x in free.strip().splitlines()[:3]):break
            assert time.monotonic()-start<43200
            time.sleep(30)
        inferall('dev',True)
        inferall('dev');scoreall('dev');lock()
        inferall('test');scoreall('test');summarize()
        save(A/'COMPLETE.json',dict(at=now(),result=sha(A/'short_query_results.json')))
    except BaseException as e:
        save(A/f'FAILURE_{time.time_ns()}.json',dict(at=now(),error=repr(e)));raise
