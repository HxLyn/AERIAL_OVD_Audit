from split import *
from PIL import Image
import numpy as np,concurrent.futures as cf
os.chdir(A);s=sys.argv[1];I=D.parent/'DIOR/JPEGImages-trainval';assert s in ('val','test');tag='di'+s;data=json.load(open(tag+'.json'));img=data['images'];assert not (A/(tag+'.ready')).exists()
def check(p):
 with Image.open(p) as im:width,height=im.size;h=hashlib.sha256(np.asarray(im.convert('RGB'))).hexdigest()
 return p.name,width,height,h
with cf.ThreadPoolExecutor(6) as pool:
 if s=='test':
  assert Path('dior.downloaded').exists();train={r[3]:r[0] for r in pool.map(check,I.glob('*.jpg'))};assert len(train)>10000
 rows=list(pool.map(check,[(I if s=='val' else A/'dior_images')/x['file_name'] for x in img]))
with open(tag+'_pixels.csv','w') as out:w=csv.writer(out);w.writerow(['name','width','height','sha256','trainval_match']);w.writerows([*r,train.get(r[3]) if s=='test' else None] for r in rows)
if s=='test':assert not any(r[3] in train for r in rows),'pixel duplicates; review before external evaluation'
mis=[]
for i,(n,width,height,h) in zip(img,rows):
 assert i['file_name']==n
 if (width,height)!=(i['width'],i['height']):mis.append((n,i['width'],i['height'],width,height));i.update(width=width,height=height)
print(s,'shape differences',len(mis),mis[:10],flush=True)
if mis:
 Path(tag+'.json').write_text(json.dumps(data))
 for j in (0,1):
  p=Path(f'{tag}{j}.json');d=json.load(open(p));d['images']=img[j::2];p.write_text(json.dumps(d))
Path(tag+'.ready').write_text(sha(tag+'.json'))
if s=='test':Path('dior.ready').write_text(sha(tag+'.json'))
