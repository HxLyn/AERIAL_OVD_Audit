from base import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl,traceback,threading
cpu=ThreadPoolExecutor(4)
futures=[];guard=threading.Lock()
def execute(action,split,k,mode,gpu=None):
    interp=PY_DINO if action=='infer' and k in ('lft','zs') else PY_OTHER
    command=[interp,'-u',str(A/'worker.py'),action,split,k,mode]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',
        PYTHONPATH=str(C/'mmdetection_lae')+':'+str(R)+':'+str(G))
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    log=A/'logs'/f'{split}_{k}_{mode}_{action}_{time.time_ns()}.log';log.parent.mkdir(exist_ok=True)
    record=dict(start=now(),action=action,split=split,model=k,condition=mode,command=command,gpu=gpu,log=str(log))
    save(log.with_suffix('.planned.json'),record);print(now(),'START',action,split,k,mode,gpu,flush=True)
    with log.open('x') as f:
        r=subprocess.run(command,cwd=A,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=10800)
    record.update(end=now(),returncode=r.returncode);save(log.with_suffix('.run.json'),record)
    assert r.returncode==0,str(log)
    print(now(),'DONE',action,split,k,mode,gpu,flush=True)
def wait_free(gpu):
    while True:
        rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        row=[list(map(int,line.split(','))) for line in rows.splitlines() if int(line.split(',')[0])==gpu][0]
        if row[1]>19000 and row[2]<10:return
        print(now(),'WAIT_GPU',gpu,row,flush=True);time.sleep(30)
def stage(split):
    plan=verify()
    from design import legacy
    queue=[j for j in plan['tasks'] if legacy(split,j[0],*j[1].split('_')) is None]
    queue=sorted(queue,key=lambda j: (j[0] not in ('lft','zs'),j[1]))
    errors=[]
    def lane(gpu):
        while True:
            with guard:
                if not queue:return
                k,mode=queue.pop(0)
            try:
                if not dest(split,k,mode).with_suffix('.ok').exists():
                    wait_free(gpu)
                execute('infer',split,k,mode,gpu)
                with guard:futures.append(cpu.submit(execute,'score',split,k,mode))
            except BaseException as e:
                with guard:errors.append(repr(e))
                print(now(),'FAILED',split,k,mode,repr(e),flush=True)
    with ThreadPoolExecutor(4) as ex:list(ex.map(lane,range(4)))
    for f in as_completed(list(futures)):
        try:f.result()
        except BaseException as e:errors.append(repr(e))
    futures.clear()
    assert not errors,errors
if __name__=='__main__':
    handle=open(A/'controller.lock','a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        ex=read(A/'EXECUTION.json')
        for f,h in ex['code'].items():assert sha(f)==h
        verify()
        if not (A/'dev_lock.json').exists():
            stage('dev')
            subprocess.run([PY_OTHER,str(A/'analysis.py'),'lock'],check=True)
        stage('test')
        subprocess.run([PY_OTHER,str(A/'analysis.py'),'summarize'],check=True)
    except BaseException as e:
        save(A/f'FAILURE_{time.time_ns()}.json',dict(at=now(),error=repr(e),traceback=traceback.format_exc()));raise
    finally:cpu.shutdown(wait=True)

