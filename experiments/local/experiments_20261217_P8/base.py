import json,hashlib,os,time,sys,subprocess,cv2,numpy as np
from pathlib import Path as P
cv2.setNumThreads(1)
A=P.cwd();C=A.parent; data=C.parent/'LAE-DINO/data/VisDrone';D=C/'_p1_20261217';I=C/'_p1b_20261217';R=C/'_r5_20261213'
models=['lft','zs','yolo','itc']; scales=[400,800]
def read(p):return json.loads(P(p).read_bytes())
def save(p,v):
 with open(p,'x') as f:json.dump(v,f,allow_nan=False,separators=(',',':'))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def folder(s,u):return A/s/str(u)
weights=[C/'weights/lae_dino_swint_fintune_dior-e612b298.pth',C/'weights/lae_dino_swint_lae1m-28ca3a15.pth',C/'yolov8s-worldv2.pt',I/'weights/itc_ovad_lae1m.pth']
words=[q['name'] for q in read(data/'annotations/val.json')['categories']]
def prep():
 from concurrent.futures import ThreadPoolExecutor
 hashes=[sha(w) for w in weights];assert hashes==list(read(D/'design.json')['weights_sha256'].values())+['8f86c9f38bf9aa8b09d0cf87900194b02ba1e9f1854f471c433a7c374cb64c59']
 allrows={};files={}
 for s,n in [('val',548),('test',1610)]:
  fn=data/f'annotations/{s}.json';files[str(fn)]=sha(fn);g=read(fn);assert [q['name'] for q in g['categories']]==words and [x['id'] for x in g['categories']]==list(range(1,11))
  assert len(g['images'])==n and [x['id'] for x in g['images']]==list(range(1,n+1));assert len({x['id'] for x in g['annotations']})==len(g['annotations'])
  for u in scales:folder(s,u).mkdir(parents=True,exist_ok=True)
  def one(im):
   f=data/im['file_name'];im0=cv2.imread(str(f));h,w=im0.shape[:2];assert (h,w)==(im['height'],im['width'])
   sm=cv2.resize(cv2.cvtColor(im0,cv2.COLOR_BGR2GRAY),(9,8),interpolation=cv2.INTER_AREA);dh=int.from_bytes(np.packbits(sm[:,1:]>sm[:,:-1]).tobytes(),'big')
   z=dict(path=im['file_name'],group=f.name.split('_')[0],sha=hashlib.sha256(im0).hexdigest(),dh=dh)
   for u in scales:
    a,b=[round(v*u/max(h,w)) for v in (w,h)];l,t=(800-a)//2,(800-b)//2;buf=np.full((800,800,3),128,np.uint8);buf[t:t+b,l:l+a]=cv2.resize(im0,(a,b),interpolation=cv2.INTER_AREA);p=folder(s,u)/(f.stem+'.png');assert cv2.imwrite(str(p),buf,[cv2.IMWRITE_PNG_COMPRESSION,1]);z[u]=[a/w,b/h,l,t,sha(p)]
   return z
  with ThreadPoolExecutor(8) as pool:rows=list(pool.map(one,g['images']))
  allrows[s]=rows
  for u in scales:
   out=read(fn)
   for im in out['images']: im.update(width=800,height=800,file_name=P(im['file_name']).stem+'.png')
   for ann in out['annotations']:
    assert ann['id']>0 and not ann.get('iscrowd') and not ann.get('ignore') and 1<=ann['image_id']<=n and 1<=ann['category_id']<=10
    a,b,l,t,_=rows[ann['image_id']-1][u];x,y,w,h=ann['bbox'];assert min(w,h)>0;ann.update(bbox=[a*x+l,b*y+t,a*w,b*h],area=a*w*b*h)
   path=folder(s,u)/'val.json';save(path,out);files[str(path)]=sha(path)
  print(s,len(rows),len(g['annotations']),flush=True)
 v,t=allrows.values();assert all(not {x[k] for x in v}&{x[k] for x in t} for k in ['sha','group']);flags=[[i,j] for i,x in enumerate(v) for j,y in enumerate(t) if (x['dh']^y['dh']).bit_count()<=4];save('images.json',allrows);files['images.json']=sha('images.json')
 for p in ['PLAN.md','base.py',D/'ap.so',R/'r5text.py',I/'itc.py',D/'cfg/zs400.py',D/'cfg/lft400.py']:files[str(p)]=sha(p)
 m=dict(started=time.time(),files=files,weights=hashes,groups=[len({x['group'] for x in rows}) for rows in (v,t)],flags=flags,words=words);print(m['groups'],len(flags));save('audit.json',m)
if __name__=='__main__':prep()
