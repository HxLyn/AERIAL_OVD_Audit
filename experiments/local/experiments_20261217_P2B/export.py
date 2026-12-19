from common import *
import cv2,math
from ultralytics import YOLOWorld
import torch
side=int(sys.argv[1]);dr=A/str(side);os.chdir(dr);m=check();v=read(dr/'trained.json')
assert sha(v['weights'])==v['sha'] and side==v['side'] and os.environ['CUDA_VISIBLE_DEVICES']==str(gpus[side]) and torch.cuda.device_count()==1
model=YOLOWorld(v['weights']);words=m['names'];assert [model.names[i] for i in range(18)]==words
model.set_classes(words)
images=read(R/'val.json')['images'];assert [x['id'] for x in images]==list(range(4033))
cv2.setNumThreads(1)
for u in scales:
    dest=dr/f'pred_{u}.json';out=dr/f'pred_{u}.ok';coverage=[];bad=0;total=0
    assert not out.exists()
    print(now(),'export',side,u,flush=True)
    with dest.open('x') as f:
        f.write('[')
        for start in range(0,len(images),predict['batch']):
            part=images[start:start+predict['batch']];arr=[cv2.imread(str(D/i['file_name'])) for i in part]
            assert all(x.shape==(1024,1024,3) for x in arr)
            result=model.predict(arr,imgsz=u,**predict);assert len(result)==len(part) and tuple(model.predictor.imgsz)==(u,u)
            for i,r in zip(part,result):
                assert r.orig_shape==(1024,1024) and [r.names[k] for k in range(18)]==words and len(r.boxes)<=300
                count=0
                for l,t,rt,b,score,c in r.boxes.data.cpu().tolist():
                    assert c==int(c) and 0<=c<18 and 0<=score<=1 and all(math.isfinite(z) for z in (l,t,rt,b))
                    if rt<=l or b<=t:bad+=1;continue
                    d=dict(image_id=i['id'],category_id=int(c)+1,score=score,bbox=[l,t,rt-l,b-t])
                    if total:f.write(',\n')
                    f.write(json.dumps(d,allow_nan=False,separators=(',',':')));total+=1;count+=1
                coverage.append([i['id'],i['file_name'],count])
            if start%800==0:print(now(),u,len(coverage),total,flush=True)
        f.write(']')
    assert len(coverage)==4033 and sum(i[-1] for i in coverage)==total and total>0
    save(out,dict(weights=v['sha'],side=side,test=u,sha=sha(dest),coverage=coverage,boxes=total,invalid=bad,at=now(),args=str(vars(model.predictor.args))))
print(now(),'export complete',side,flush=True)
