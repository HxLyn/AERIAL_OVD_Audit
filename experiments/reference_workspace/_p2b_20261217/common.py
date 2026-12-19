from pathlib import Path
import json,hashlib,os,csv,collections,sys,datetime,subprocess
A=Path(__file__).resolve().parent
R=A.parent/'_r6_20261213'
D=A.parent.parent/'LAE-DINO/data/LAE-FOD/DOTAv2/images'
pt=A.parent/'yolov8s-worldv2.pt'
clip=Path('/opt/aerial-audit/weights/clip/ViT-B-32.pt')
scales=(640,800,1280)
gpus={640:0,960:2}
params=dict(epochs=32,batch=8,nbs=64,seed=20261031,deterministic=True,workers=4,optimizer='AdamW',lr0=.000455,momentum=.9,weight_decay=.0005,warmup_bias_lr=0.,scale=.25,multi_scale=0.,amp=True,plots=False,cache=False,val=False,save=True,save_period=4,close_mosaic=10,mosaic=1.,patience=100,resume=False,device=0)
predict=dict(batch=8,conf=.001,iou=.7,max_det=300,agnostic_nms=False,half=False,augment=False,device=0,save=False,verbose=False,rect=False)
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as r:
        for b in iter(lambda:r.read(1024**2),b''): h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with open(p,'x') as w:json.dump(x,w,indent=1,allow_nan=False)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def check():
    assert sha(A/'inputs.json')==(A/'inputs.sha256').read_text().split()[0]
    m=read(A/'inputs.json');assert m['params']==params and m['predict']==predict
    for f,h in m['files'].items():assert sha(f)==h,f
    return m
if __name__=='__main__':
    import yaml,importlib.metadata
    assert sha(pt)=='9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792'
    assert sha(R/'train.json')=='9a872b7cb9fb474a1fc41acb3a0c669a511612c4aa4d47c120e165681dec85aa'
    assert sha(R/'val.json')=='09ae5035b418d00e698904a8eadd99ee590aebc70ed624183275a3b10b71fa25'
    hashes=read(R/'split.json')['hashes']
    for f,h in hashes.items():assert sha(f)==h,f
    files=[pt,clip,R/'train.json',R/'val.json',R/'membership.csv',R/'split.json',R/'ap.so',R/'ap.cpp',R/'new/design.json',R/'score.py',A/'common.py']
    membership=list(csv.DictReader(open(R/'membership.csv'))); assert len(membership)==17480
    support={};parents={};names=None
    for side in gpus:
        dr=A/str(side);dr.mkdir();(dr/'config').mkdir()
        for q in ['labels','images']:(dr/q).mkdir()
    for split,n,pcount,ng in [('train',13447,1829,473548),('val',4033,593,139607)]:
        data=read(R/(split+'.json'));images=data['images']; cats={c['id']-1:c['name'] for c in data['categories']}
        assert list(cats)==list(range(18)) and names in (None,cats);names=cats
        idx={i['id']:i['file_name'] for i in images};assert len(idx)==len(images) and all(i['height']==i['width']==1024 for i in images)
        expected={r['file']:int(r['ngt']) for r in membership if r['split']==split};assert set(idx.values())==expected.keys() and len(expected)==n
        parents[split]={f.split('_')[0] for f in expected};assert len(parents[split])==pcount
        boxes=collections.defaultdict(list);clipped=0
        for b in data['annotations']:
            x,y,w,h=b['bbox'];l,t,r,bt=max(x,0),max(y,0),min(1024,x+w),min(1024,y+h);clipped+=int((l,t,r,bt)!=(x,y,x+w,y+h))
            assert l<r and t<bt and not b.get('iscrowd') and not b.get('ignore') and b['category_id']-1 in names
            boxes[idx[b['image_id']]].append('%d %.10f %.10f %.10f %.10f\n'%(b['category_id']-1,(l+r)/2048,(t+bt)/2048,(r-l)/1024,(bt-t)/1024))
        assert sum(expected.values())==ng and {f:len(v) for f,v in boxes.items()}==expected
        dig=hashlib.sha256()
        for side in gpus:
            for q in ['labels','images']:(A/str(side)/q/split).mkdir()
        for f in sorted(expected):
            assert Path(f).name==f and f.endswith('.png') and (D/f).is_file() and len(set(boxes[f]))==len(boxes[f])
            payload=''.join(boxes[f]).encode();dig.update(f.encode()+b'\0'+payload)
            for side in gpus:
                dr=A/str(side);(dr/'images'/split/f).symlink_to(D/f);lp=dr/'labels'/split/(Path(f).stem+'.txt');lp.write_bytes(payload);assert lp.read_bytes()==payload
        support[split]=dict(rows=len(images),unique=n,parents=pcount,gt=ng,clipped_for_yolo=clipped,labels_sha=dig.hexdigest());print(now(),split,support[split],flush=True)
    assert not parents['train']&parents['val']
    for side in gpus:
        dr=A/str(side);y=dr/'data.yaml';y.write_text(yaml.safe_dump(dict(path=str(dr),train='images/train',val='images/val',names=names)));files.append(y)
    save(A/'inputs.json',dict(created=now(),support=support,parent_overlap=0,params=params,predict=predict,names=list(names.values()),gpus=gpus,scales=scales,files={str(p):sha(p) for p in files},versions={i:importlib.metadata.version(i) for i in ['ultralytics','torch','torchvision','numpy','pycocotools']}))
    (A/'inputs.sha256').write_text(sha(A/'inputs.json')+'  inputs.json\n');print(now(),'SEALED',flush=True)
