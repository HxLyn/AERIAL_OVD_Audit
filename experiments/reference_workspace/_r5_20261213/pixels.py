import cv2,numpy as np,hashlib,collections,json,concurrent.futures,csv,os
from pathlib import Path
A=Path(__file__).resolve().parent;D=Path('../LAE-DINO/data/LAE-FOD/DOTAv2');cv2.setNumThreads(1)
def data(s):return json.loads((D/f'DOTAv2_{s}.json').read_bytes())
val=data('val');train=data('train');tr=collections.defaultdict(list);va=collections.defaultdict(list);counts=collections.Counter(g['image_id'] for g in val['annotations'])
for z,m in [(val,va),(train,tr)]:
 for i in z['images']:m[i['file_name'].split('_')[0]].append(i)
def read(im):
 a=cv2.imread(str(D/'images'/im['file_name']));assert a.shape==(1024,1024,3);return a
def filehash(i):return (i['file_name'],hashlib.sha256((D/'images'/i['file_name']).read_bytes()).hexdigest())
def probes(a):
 for y in [0,992,496,240,752]:
  for x in [0,992,496,240,752]:
   if x not in [0,992] and y not in [0,992]:continue
   r=a[y:y+32,x:x+32];v=cv2.cvtColor(r,cv2.COLOR_BGR2GRAY)
   if v.std()<8:continue
   j,i=divmod(int(np.argmax(np.abs(v-v.mean()))),32);yield x+i,y+j,tuple(map(int,r[j,i]))
def check(a,b,pts):
 # validate exact full translated rectangle; no registration from filenames
 seen=set()
 for x,y,color in pts:
  hits=cv2.findNonZero(cv2.inRange(b,color,color))
  if hits is None or len(hits)>200:continue
  for u,v in hits[:,0,:]:
   dx,dy=int(u)-x,int(v)-y
   if (dx,dy) in seen or max(abs(dx),abs(dy))>960:continue
   seen.add((dx,dy));x0=max(0,-dx);y0=max(0,-dy);w=1024-abs(dx);h=1024-abs(dy)
   if not np.array_equal(a[y:y+2,x:x+2],b[v:v+2,u:u+2]):continue
   ra=a[y0:y0+h,x0:x0+w];rb=b[y0+dy:y0+dy+h,x0+dx:x0+dx+w]
   if not np.array_equal(ra,rb):continue
   g=cv2.cvtColor(ra,cv2.COLOR_BGR2GRAY);sd=g.std()
   if sd>=12 and np.count_nonzero(np.bincount(g.ravel()))>=64:return [dx,dy,w,h,w*h,round(float(sd),3),hashlib.sha256(ra.tobytes()).hexdigest()]
def work(p):
 out=[];ls=[(i,read(i)) for i in va[p]];ls=[(i,a,list(probes(a))) for i,a in ls]
 for j in tr[p]:
  b=read(j)
  for i,a,pts in ls:
   z=check(a,b,pts)
   if z:out.append([p,i['file_name'],j['file_name']]+z)
 return out
with concurrent.futures.ThreadPoolExecutor(7) as pool:
 with open(A/'pixel_pairs.csv','w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['prefix','val','train','dx_val_to_train','dy_val_to_train','width','height','area','gray_sd','bgr_sha256']);matches=collections.defaultdict(list)
  for k,rows in enumerate(pool.map(work,sorted(va))):
   for r in rows:writer.writerow(r);matches[r[1]].append(r)
   if k%30==0:print(k,len(matches),flush=True);f.flush()
 hashes=dict(pool.map(filehash,train['images']+val['images']))
 refs={hashes[i['file_name']] for i in train['images']}
 with open(A/'tile_source.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['tile_id','split','basename','prefix','n_gt','train_same_prefix','exact_cross_file','translated_train_matches','largest_verified_area','parent_id','r','gsd_parent_m','join_status','sha256'])
  for i in val['images']:
   n=i['file_name'];p=n.split('_')[0];w.writerow([i['id'],'val',n,p,counts[i['id']],len(tr[p]),int(hashes[n] in refs),len(matches[n]),max([r[7] for r in matches[n]]+[0]),'','','','source metadata unavailable',hashes[n]])
print('finished')
