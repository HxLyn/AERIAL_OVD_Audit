from core import *
from prepare11 import verify
import threading

def call(job,gpu):
    k,u=job;tag=k+str(u or '');is_y=k=='yolo';env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');cwd=A if is_y else A.parent/'mmdetection_lae'
    if is_y:cmd=[sys.executable,'-u','world.py','test']
    else:
        env['PYTHONPATH']='.:'+str(R);m=read(R/f'cfg/{tag}_800.json');cmd=['/opt/conda/envs/lae/bin/python','tools/test.py',str(A/'cfg'/(tag+'.py')),m['ckpt'],'--work-dir',str(A/'work'/tag)]
    out=[raw('test',k,v) for v in (scales if is_y else [u])];p=P('test')/(tag+'.done')
    if p.exists():
        assert read(p)['files']=={str(f):sha(f) for f in out};return
    if not is_y:assert not out[0].exists(),'check unverified export'
    free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits']));assert free>=19000,('busy',gpu,free)
    log=P('logs')/('test_'+tag+'_'+str(int(time.time())));print(stamp(),'start',gpu,tag,log,flush=True)
    with log.open('x') as f:
        print(stamp(),cmd,file=f,flush=True);subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    save(p,dict(cmd=cmd,gpu=gpu,log=str(log),at=stamp(),files={str(f):sha(f) for f in out}));print(stamp(),'done',gpu,tag,flush=True)

def run():
    verify();assert not P('test/exports.json').exists()
    for f,h in check('test/input.json')['files'].items():assert sha(f)==h,f
    import queue
    jobs=queue.Queue();jobs.put(('yolo',None))
    for u in scales:
        for k in keys[:2]:jobs.put((k,u))
    smi=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);free=[i for i,m,a in (map(int,r.split(',')) for r in smi.splitlines()) if m>=21000 and a<5];assert free,'no free GPU'
    def worker(g):
        while True:
            try:job=jobs.get_nowait()
            except queue.Empty:return
            call(job,g)
    with cf.ThreadPoolExecutor(len(free)) as pool:list(pool.map(worker,free))
    files={}
    for k in keys:
        for u in scales:
            f=raw('test',k,u);info=read(P('test')/(k+('' if k=='yolo' else str(u))+'.done'));assert sha(f)==info['files'][str(f)];files[str(f)]=sha(f);files[info['log']]=sha(info['log'])
            if k=='yolo':files[str(f.with_suffix('.ok'))]=sha(f.with_suffix('.ok'))
    from match import dets
    for k in keys:
        for u in scales:
            imgs=read(canvas('test',u)/'val.json')['images'];cnt=np.zeros(11738,int)
            for d in dets('test',k,u,imgs):cnt[d['image_id']]+=1
            assert cnt.max()<=300;print(stamp(),'coverage',k,u,len(imgs),cnt.sum(),cnt.max(),flush=True)
    seal('test/exports.json',dict(files=files,dev_lock=sha('dev/lock.json'),input_sha=sha('test/input.json'),test_ap_seen=False))
if __name__=='__main__':run()
