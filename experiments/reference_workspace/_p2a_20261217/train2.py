from common import *
import math
side=int(sys.argv[1]);gpu=gpus[side];dr=A/str(side);os.chdir(dr)
assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu) and not (dr/'fit2').exists()
m=check()
import torch
from ultralytics import YOLOWorld
from ultralytics.utils import WEIGHTS_DIR
assert Path(WEIGHTS_DIR)==clip.parent.parent and torch.cuda.device_count()==1
print(now(),'START',side,gpu,torch.cuda.get_device_properties(0),flush=True)
def verify_loader(t):
    assert t.batch_size==params['batch'] and t.args.imgsz==side and t.epochs==32 and t.args.seed==params['seed'] and list(t.data['names'].values())==m['names']
    for name,loader in [('train',t.train_loader),('val',t.test_loader)]:
        ref=m['support'][name];ds=loader.dataset
        counts=[len(x['cls']) for x in ds.labels];assert len(set(ds.im_files))==len(counts)==ref['unique'] and sum(counts)==ref['gt'],(name,len(counts),sum(counts))
        print('LOADER_VERIFIED',name,len(counts),sum(counts),max(counts),flush=True)
    print(now(),'TRAIN_VERIFIED',t.args.seed,type(t.optimizer).__name__,t.batch_size,t.accumulate,t.amp,flush=True)
def tick(t):
    n=getattr(t,'p2n',0)+1;t.p2n=n
    if n not in (1,5,20) and n%100!=0:return
    assert t.batch_size==params['batch'] and t._oom_retries==0; loss=[float(z.detach()) for z in t.loss_items.values()];assert all(math.isfinite(z) for z in loss),loss
    with (dr/'steps.jsonl').open('a') as f:print(json.dumps(dict(at=now(),epoch=t.epoch+1,step=n,loss=loss,peak_MiB=round(torch.cuda.max_memory_allocated()/1048576))),file=f)
model=YOLOWorld(str(pt));model.add_callback('on_train_start',verify_loader);model.add_callback('on_train_batch_end',tick)
model.train(data=str(dr/'data.yaml'),project=str(dr),name='fit2',imgsz=side,**params)
assert model.trainer._oom_retries==0 and model.trainer.batch_size==params['batch']
last=dr/'fit2/weights/last.pt';rows=list(csv.DictReader(open(dr/'fit2/results.csv')));assert len(rows)==32 and int(next(iter(rows[-1].values())))==32
save(dr/'trained.json',dict(at=now(),side=side,weights=str(last),sha=sha(last),args=sha(dr/'fit2/args.yaml'),metrics=sha(dr/'fit2/results.csv')))
