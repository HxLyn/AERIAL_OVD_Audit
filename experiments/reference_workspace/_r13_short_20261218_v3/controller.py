from prompt import *
import concurrent.futures as cf
import threading

leases = set()
lease_lock = threading.Lock()


def acquire_gpu():
    start = time.monotonic()
    while True:
        with lease_lock:
            rows = subprocess.check_output([
                'nvidia-smi', '--query-gpu=index,uuid,memory.free',
                '--format=csv,noheader,nounits'], text=True).strip().splitlines()
            apps = subprocess.check_output([
                'nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                '--format=csv,noheader,nounits'], text=True).strip().splitlines()
            occupied = {row.split(',')[0].strip() for row in apps if ',' in row}
            available = {}
            for row in rows:
                index, uuid, free = [v.strip() for v in row.split(',')]
                if uuid not in occupied and int(free) >= 19000:
                    available[int(index)] = int(free)
            for gpu in [2, 3, 0, 1]:
                if gpu in available and gpu not in leases:
                    leases.add(gpu)
                    print(now(), 'GPU_ACQUIRED', gpu, flush=True)
                    return gpu
        assert time.monotonic() - start < 43200, 'GPU resource wait exceeded12h'
        time.sleep(10)


def runone(k, split, smoke=False):
    gpu = acquire_gpu()
    try:
        for mode in MODES:
            free = int(subprocess.check_output([
                'nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                '--format=csv,noheader,nounits']))
            assert free >= 19000, (gpu, free)
            log = A/'logs'/f'{split}_{k}_{mode}_{smoke}_{time.time_ns()}.log'
            log.parent.mkdir(exist_ok=True)
            py = PY_DINO if k in ['lft', 'zs'] else PY_OTHER
            cmd = [py, '-u', str(A/'prompt.py'), 'infer', split, k, mode]
            if smoke:
                cmd.append('smoke')
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONPATH=str(C/'mmdetection_lae')+os.pathsep+str(R))
            print(now(), 'START', split, k, mode, smoke, 'GPU', gpu, flush=True)
            with log.open('x') as f:
                result = subprocess.run(cmd, cwd=A, env=env, stdout=f,
                                        stderr=subprocess.STDOUT, timeout=14400)
            save(log.with_suffix('.run.json'), dict(
                at=now(), command=cmd, returncode=result.returncode, gpu=gpu))
            assert result.returncode == 0, str(log)
            print(now(), 'DONE', split, k, mode, smoke, 'GPU', gpu, flush=True)
    finally:
        with lease_lock:
            leases.remove(gpu)
        print(now(), 'GPU_RELEASED', gpu, flush=True)


def inferall(split, smoke=False):
    with cf.ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(runone, k, split, smoke) for k in ['yolo', 'lft', 'zs']]
        for future in futures:
            future.result()


def scoreall(split):
    def one(task):
        k, mode = task
        log = A/'logs'/f'score_{split}_{k}_{mode}_{time.time_ns()}.log'
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='1')
        cmd = [PY_OTHER, '-u', str(A/'prompt.py'), 'score', split, k, mode]
        print(now(), 'SCORE_START', split, k, mode, flush=True)
        with log.open('x') as f:
            result = subprocess.run(cmd, cwd=A, env=env, stdout=f,
                                    stderr=subprocess.STDOUT, timeout=14400)
        save(log.with_suffix('.run.json'), dict(at=now(), command=cmd, returncode=result.returncode))
        assert result.returncode == 0, str(log)
        print(now(), 'SCORE_DONE', split, k, mode, flush=True)
    with cf.ThreadPoolExecutor(2) as pool:
        list(pool.map(one, itertools.product(MODELS, MODES)))


if __name__ == '__main__':
    import fcntl
    os.chdir(A)
    handle = open('controller.lock', 'a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        verify_plan()
        print(now(), 'DYNAMIC_PER_GPU_SCHEDULING', flush=True)
        inferall('dev', True)
        inferall('dev')
        scoreall('dev')
        lock()
        inferall('test')
        scoreall('test')
        summarize()
        save(A/'COMPLETE.json', dict(at=now(), result=sha(A/'short_query_results.json')))
    except BaseException as e:
        save(A/f'FAILURE_{time.time_ns()}.json', dict(at=now(), error=repr(e)))
        raise
