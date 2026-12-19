"""Execute locked geometry controls without changing previous experiment folders."""
from geometry import *
import concurrent.futures as cf

def job(k,gpu,split,smoke=False):
    py=PY_DINO if k in ['lft','zs'] else PY_OTHER
    for mode in MODES:
        free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        assert free>=19000,('GPU_BUSY',gpu,free)
        tag=f'{"smoke" if smoke else split}_{k}_{mode}'
        log=A/'logs'/(tag+'_'+str(time.time_ns())+'.log');log.parent.mkdir(exist_ok=True)
        cmd=[py,'-u',str(A/'geometry.py'),'infer',split,k,mode]+(['smoke'] if smoke else [])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(C/'mmdetection_lae')+os.pathsep+str(R))
        print(now(),'START',tag,log,flush=True)
        with log.open('x') as f:
            p=subprocess.run(cmd,cwd=A,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=14400)
        record=dict(at=now(),command=cmd,returncode=p.returncode,log=str(log),gpu=gpu,smoke=smoke)
        save(log.with_suffix('.run.json'),record)
        if p.returncode:raise RuntimeError(record)
        print(now(),'DONE',tag,flush=True)

def parallel_infer(split,smoke=False):
    with cf.ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(job,k,g,split,smoke) for g,k in enumerate(MODELS)]
        for f in futures:f.result()

def scores(split):
    # Two matching processes limit RAM pressure from full exported predictions.
    def one(task):
        k,mode=task;log=A/'logs'/f'score_{split}_{k}_{mode}_{time.time_ns()}.log'
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1')
        with log.open('x') as f:
            subprocess.run([PY_OTHER,'-u',str(A/'geometry.py'),'score',split,k,mode],cwd=A,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(one,itertools.product(MODELS,MODES)))

if __name__=='__main__':
    import fcntl
    os.chdir(A);handle=open('controller.lock','a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        verify_plan()
        if not (A/'inputs.json').exists():prepare()
        parallel_infer('dev',True)
        if not (A/'dev_lock.json').exists():parallel_infer('dev');scores('dev');lock()
        parallel_infer('test');scores('test');summarize()
        save(A/'COMPLETE.json',dict(at=now(),result=sha(A/'geometry_results.json')))
    except BaseException as exc:
        save(A/('FAILURE_'+str(time.time_ns())+'.json'),dict(at=now(),error=repr(exc)))
        raise
