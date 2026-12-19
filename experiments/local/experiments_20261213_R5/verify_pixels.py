from pathlib import Path
import csv,json,collections,numpy as np,hashlib,concurrent.futures
from PIL import Image
A=Path(__file__).resolve().parent;D=Path('../LAE-DINO/data/LAE-FOD/DOTAv2');t=D/'processed_DOTAv2_train.json';v=D/'DOTAv2_val.json';tr=json.load(open(t));va=json.load(open(v));train={r['id']:r['file_name'] for r in tr['images']};labels=collections.defaultdict(set);val=collections.defaultdict(list);pairs=collections.defaultdict(list)
for g in tr['annotations']:labels[train[g['image_id']]].add((g['category_id'],*g['bbox']))
for g in va['annotations']:val[g['image_id']].append(g)
assert len(labels)==16606 and len(tr['images'])==17563
for r in csv.DictReader(open(A/'pixel_pairs.csv')):pairs[r['val']].append(r)
def read(p):return np.array(Image.open(D/'images'/p).convert('RGB'))
def check(i):
 name=i['file_name'];img=read(name);mask=np.zeros((1024,1024),bool);correspond=set();contained=set();gt=val[i['id']];boxes=[]
 for r in pairs[name]:
  assert r['train'] in labels
  b=read(r['train']);dx,dy,w,h=map(int,[r['dx_val_to_train'],r['dy_val_to_train'],r['width'],r['height']]);x0=max(0,-dx);y0=max(0,-dy);x1=x0+w;y1=y0+h;region=img[y0:y1,x0:x1];assert np.array_equal(region,b[y0+dy:y1+dy,x0+dx:x1+dx]);assert hashlib.sha256(region[:,:,::-1].tobytes()).hexdigest()==r['bgr_sha256'];mask[y0:y1,x0:x1]=True
  for g in gt:
   x,y,a,c=g['bbox'];k=g['id']
   if x>=x0 and y>=y0 and x+a<=x1 and y+c<=y1:
    contained.add(k)
    if (g['category_id'],x+dx,y+dy,a,c) in labels[r['train']]:correspond.add(k)
 return dict(id=i['id'],file=name,pairs=len(pairs[name]),verified_pixels=int(mask.sum()),gt=len(gt),inside_one_train_region=len(contained),same_class_box=len(correspond))
with concurrent.futures.ThreadPoolExecutor(6) as pool:rows=list(pool.map(check,va['images']))
with open(A/'pixel_coverage.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps(dict(processed_sha=hashlib.sha256(t.read_bytes()).hexdigest(),n_tiles=len(rows),tiles_match=sum(x['pairs']>0 for x in rows),different_prefix_not_screened=True,**{k:sum(r[k] for r in rows) for k in list(rows[0])[2:]})))
