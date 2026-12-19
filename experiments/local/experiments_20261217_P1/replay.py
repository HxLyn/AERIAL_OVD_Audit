from core import *
import ast
os.environ.update(YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',HF_HUB_OFFLINE='1',WANDB_MODE='disabled')
from ultralytics import YOLO
import torch
m=YOLO(str(ypt));m.set_classes(words);assert list(m.names.values())==words
print(type(m).__name__,type(m.model).__name__,len(m.names));results={}
for u in scales:
    folder=canvas('dev',u);ims=read(folder/'val.json')['images'];stored=read(raw('dev','yolo',u));total=0;err=0
    # Reproduce exported arrays via the path-based API in equal-size batches; no changed settings.
    for start in (0,152,576):
        items=ims[start:start+8];a=m.predict([str(folder/x['file_name']) for x in items],**opts)
        for x,r in zip(items,a):
            assert P(r.path).name==x['file_name'];pred=[row for row in stored if row['image_id']==x['id']];assert len(pred)==len(r.boxes)
            for b,row in zip(r.boxes.data.cpu().tolist(),pred):
                l,t,rt,bt,s,c=b;assert r.names[int(c)]==words[row['category_id']-1];err=max(err,max(abs(v-w) for v,w in zip([l,t,rt-l,bt-t,s],row['bbox']+[row['score']])));total+=1
    assert err<1e-5;results[u]=dict(images=24,matched=total,max_delta=err);print(u,results[u])
save('dev/replay.json',dict(results=results,at=stamp(),model=type(m).__name__,network=type(m.model).__name__,nclasses=len(m.names),names=m.names))
