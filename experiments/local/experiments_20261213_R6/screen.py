import cv2,numpy as np,concurrent.futures as cf, time
from split import *
cv2.setNumThreads(1)
def fingerprint(row):
 n=row['file'];buf=(D/'images'/n).read_bytes();im=cv2.imdecode(np.frombuffer(buf,'uint8'),1);assert im.shape==(1024,1024,3);g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);p=cv2.goodFeaturesToTrack(g,180,0.005,22,blockSize=5);h={}
 if p is not None:
  for x,y in p.reshape(-1,2).astype(int):
   if 32<=x<=992 and 32<=y<=992:
    q=im[y-32:y+32,x-32:x+32]; h[hashlib.blake2b(q.tobytes(),digest_size=12).digest()]=(int(x),int(y))
 return n,hashlib.sha256(im).hexdigest(),h
rows=sorted(csv.DictReader(open(A/'membership.csv')),key=lambda x:x['split'],reverse=True);ix=C.defaultdict(list);full={};matches=[];bad=set()
with cf.ThreadPoolExecutor(10) as pool,open(A/'pixel_hash.csv','w') as fw:
 w=csv.writer(fw);w.writerow(['tile','rgb_bgr_sha256','corners'])
 for j,(r,(n,d,h)) in enumerate(zip(rows,pool.map(fingerprint,rows))):
  w.writerow([n,d,len(h)])
  if r['split']=='val':
   full[d]=n
   for k,v in h.items():ix[k].append((n,*v))
  else:
   if d in full:bad.add(n);matches.append([n,full[d],0,0,'full'])
   hits=C.Counter((other,x-u,y-v) for k,(x,y) in h.items() for other,u,v in ix.get(k,()) if len(ix[k])<=6)
   for key,count in hits.items():
    if count>=2:matches.append([n,*key,count]);bad.add(n)
  if j%2000==0:print(time.ctime(),j,len(bad),flush=True)
with open(A/'conflicts.csv','w') as f:w=csv.writer(f);w.writerow(['train','val','dx','dy','patches']);w.writerows(matches)
print('done',len(rows),len(matches),len(bad),flush=True);(A/'screen.json').write_text(json.dumps(sorted(bad)))
