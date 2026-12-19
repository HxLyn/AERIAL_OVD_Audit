from base import *
import re
s=sys.argv[1];assert s in ['val','test'];audit=read('audit.json')
for p,h in audit['files'].items(): assert sha(p)==h
if s=='test':
 assert sha('lock.json')==P('lock.sha256').read_text().strip()
 for p,h in read('lock.json')['files'].items():assert sha(p)==h,p
images=read('images.json')[s]
os.environ.update(YOLO_AUTOINSTALL='false',YOLO_OFFLINE='true',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled')
for k in sys.argv[2:]:
 idx=models.index(k);wt=weights[idx];assert sha(wt)==audit['weights'][idx];print(time.time(),s,k,os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
 if k=='itc':
  import torch
  sys.path.insert(0,str(I));os.chdir(I);import itc;torch.manual_seed(20261217);net,post=itc.model();os.chdir(A)
 if k=='yolo':
  from ultralytics import YOLO
  net=YOLO(str(wt));net.set_classes(words);assert list(net.names.values())==words
 for u in scales:
  d=folder(s,u);gt=read(d/'val.json');assert len(gt['images'])==len(images)
  for im,z in zip(gt['images'],images):assert sha(d/im['file_name'])==z[str(u)][-1]
  out=d/(k+('.pkl' if idx<2 else '.json'));ok=d/(k+'.ok')
  if ok.exists():assert sha(out)==read(ok)['sha'];continue
  assert not out.exists()
  if idx<2:
   raw=(D/f'cfg/{k}400.py').read_text();src=raw[:raw.index('test_dataloader =')];assert str(wt) in src
   st=raw[raw.index('test_dataloader ='):];st=re.sub(r'classes=\(.*?\)', 'classes='+repr(tuple(words)),st,flags=re.S);st=re.sub(r'words=\[.*?\]','words='+repr(words),st,flags=re.S);st=st.replace(str(D/'canvas/400'),str(d)).replace(str(D/f'test/{k}400.pkl'),str(out)).replace(str(D/f'work/{k}400'),str(d/f'work_{k}'))
   assert str(D) not in st and str(out) in st and 'airplane' not in st and 'pedestrian' in st
   cfg=d/(k+'.py');cfg.write_text(src+st);subprocess.run(['/opt/conda/envs/lae/bin/python','tools/test.py',str(cfg),str(wt),'--work-dir',str(d/f'work_{k}')],cwd=C/'mmdetection_lae',env=dict(os.environ,PYTHONPATH='.:'+str(R)),check=True)
  else:
   rows=[];cover=[]
   for offset in range(0,len(images),8):
    ims=gt['images'][offset:offset+8];xs=[cv2.imread(str(d/im['file_name'])) for im in ims]
    if k=='itc':
     with torch.no_grad():
      y=net(torch.from_numpy(np.stack([cv2.cvtColor(x,cv2.COLOR_BGR2RGB) for x in xs])).permute(0,3,1,2).contiguous().cuda().float()/255,None,[words]*len(xs));z=y['pred_logits'];assert z.shape[1]==500 and z.shape[2] in (10,11) and torch.isfinite(z).all(),z.shape
      y['pred_logits']=z[:,:,:10];ps=post(y,torch.full((len(xs),2),800.,device='cuda'));pred=[torch.cat([p['boxes'],p['scores'][:,None],p['labels'][:,None]],dim=1).cpu().tolist() for p in ps]
    else:
     r=net.predict(xs,**read(D/'dev/input.json')['yolo']);pred=[q.boxes.data.cpu().tolist() for q in r];assert all(q.orig_shape==(800,800) for q in r)
    assert len(pred)==len(xs)
    for im,boxes in zip(ims,pred):
     assert len(boxes)<=300 and (k!='itc' or len(boxes)==300);cover.append([im['id'],len(boxes)])
     for x,y,r,b,v,c in boxes:
      assert 0<=c<10 and c==int(c);rows.append(dict(image_id=im['id'],category_id=int(c)+1,bbox=[x,y,r-x,b-y],score=v))
    if offset%400==0:print(s,k,u,offset,flush=True)
   save(out,rows);save(d/(k+'.coverage'),cover)
  save(ok,dict(sha=sha(out),finished=time.time(),weight=sha(wt),script=sha(__file__),gt=sha(d/'val.json'),gpu=os.environ['CUDA_VISIBLE_DEVICES']));print('done',s,u,k,flush=True)
