from pathlib import Path
import json,cv2,numpy as np,concurrent.futures,copy,hashlib
A=Path(__file__).resolve().parent;D=A.parent.parent/'LAE-DINO/data/LAE-FOD/DIOR';gt=json.loads((D/'DIOR_val.json').read_bytes());cv2.setNumThreads(1)
assert len(gt['images'])==586 and len(gt['annotations'])==3379
for c in (400,560,800):
 for s in (800,1024):
  d=A/f'canvas/{c}_{s}'; d.mkdir(parents=True,exist_ok=True);z=copy.deepcopy(gt);p=(s-c)//2
  for x in z['images']:x.update(width=s,height=s,file_name=Path(x['file_name']).stem+'.png')
  for b in z['annotations']:
   x,y,w,h=np.array(b['bbox'])*c/800;b.update(bbox=[x+p,y+p,w,h],area=w*h);assert x>=0 and y>=0 and x+w<=c+1e-6 and y+h<=c+1e-6
  (d/'val.json').write_text(json.dumps(z))
def make(i):
 f=D/'JPEGImages-trainval'/i['file_name']; im=cv2.imread(str(f));assert im.shape==(800,800,3)
 for c in (400,560,800):
  content=cv2.resize(im,(c,c),interpolation=cv2.INTER_LANCZOS4) if c!=800 else im
  for s in (800,1024):
   p=(s-c)//2;out=cv2.copyMakeBorder(content,p,p,p,p,cv2.BORDER_CONSTANT,value=(128,128,128));dest=A/f'canvas/{c}_{s}'/(f.stem+'.png');assert cv2.imwrite(str(dest),out,[cv2.IMWRITE_PNG_COMPRESSION,1]);assert np.array_equal(cv2.imread(str(dest))[p:p+c,p:p+c],content)
 return hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f)
with concurrent.futures.ThreadPoolExecutor(6) as pool:(A/'canvas.sha').write_text('\n'.join(pool.map(make,gt['images']))+'\n')
(A/'canvas.ready').touch()
