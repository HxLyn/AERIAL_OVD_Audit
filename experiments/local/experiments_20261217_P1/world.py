from core import *
os.environ.update(YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',HF_HUB_OFFLINE='1',WANDB_MODE='disabled')
split=sys.argv[1];rec=check('dev/input.json');assert rec['words']==words and rec['yolo']==opts and rec['files']['world.py']==sha('world.py') and rec['files'][str(ypt)]==sha(ypt) and rec['files'][str(clip)]==sha(clip)
assert split in ('dev','test')
if split=='test':check('dev/lock.json');check('test/input.json')
from ultralytics import YOLO
import torch
print(stamp(),split,torch.cuda.get_device_name(0),os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
model=YOLO(str(ypt));model.set_classes(words);assert list(model.names.values())==words
for u in scales:
    dest=raw(split,'yolo',u);dr=canvas(split,u);images=read(dr/'val.json')['images'];rows=[];cover=[];start=time.monotonic();n=opts['batch']
    if dest.with_suffix('.ok').exists():assert sha(dest)==read(dest.with_suffix('.ok'))['sha'];continue
    for off in range(0,len(images),n):
        batch=images[off:off+n];files=[dr/x['file_name'] for x in batch];results=model.predict([cv2.imread(str(p)) for p in files],**opts);assert len(batch)==len(results)
        for x,r in zip(batch,results):
            assert r.orig_shape==(800,800) and [r.names[i] for i in range(20)]==words and len(r.boxes)<=300
            cover.append([x['id'],x['file_name'],len(r.boxes)])
            for l,t,rt,b,score,c in r.boxes.data.cpu().tolist():
                assert 0<=c<20 and int(c)==c
                rows.append(dict(image_id=x['id'],category_id=int(c)+1,score=score,bbox=[l,t,rt-l,b-t]))
        if off%400==0:print(stamp(),u,len(cover),len(rows),flush=True)
    assert len(cover)==len(images)==(586 if split=='dev' else 11738);save(dest,rows);save(dest.with_suffix('.ok'),dict(sha=sha(dest),covered=cover,boxes=len(rows),seconds=time.monotonic()-start,finished=stamp(),actual=str(vars(model.predictor.args))))
    print(stamp(),'done',u,len(cover),len(rows),flush=True)
