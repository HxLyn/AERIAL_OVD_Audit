from pathlib import Path
import hashlib,json,tarfile,collections as C, csv,os,sys
A=Path(__file__).resolve().parent; D=A.parent.parent/'LAE-DINO/data/LAE-FOD/DOTAv2'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def raw(ver,s):return A/'meta'/f'dotav{ver}_annotations_{s}.tar.gz'
def pref(n):return n.split('_')[0]
if __name__=='__main__':
 groups={}; source={};support={}; rows=[]; names=set(); dest={s:dict(images=[],annotations=[]) for s in ['train','val']}
 for s,count,md in [('train',1830,'04d3d626df2203053b7f06581b3b0667'),('val',593,'ec53c1dbcfc125d7532bd6a065c647ac')]:
  f=raw('2.0',s); assert hashlib.md5(f.read_bytes()).hexdigest()==md;source[str(f)]=sha(f)
  with tarfile.open(f) as t:ids=[Path(m.name).stem for m in t if m.isfile() and m.name.endswith('.txt')]
  assert len(ids)==len(set(ids))==count and not set(groups)&set(ids);groups.update(dict.fromkeys(ids,s))
 for old in ['train','val']:
  f=D/f'DOTAv2_{old}.json';source[str(f)]=sha(f);d=json.load(open(f));boxes=C.defaultdict(list)
  for b in d['annotations']: boxes[b['image_id']].append(b)
  for i in d['images']:
   n=i['file_name'];p=pref(n);s=groups[p]; assert n not in names and (D/'images'/n).is_file();names.add(n);out=dest[s];assert out.setdefault('categories',d['categories'])==d['categories']; bb=boxes.pop(i['id']); assert bb and i['width']==i['height']==1024
   size=200 if s=='train' else len(bb);rows.append([n,p,s,old,i['id'],len(out['images']),len(bb)])
   for j in range(0,len(bb),size):
    k=len(out['images']);out['images'].append(dict(i,id=k))
    for b in bb[j:j+size]:out['annotations'].append(dict(b,image_id=k,id=len(out['annotations'])+1))
  assert not boxes
 print('absent',set(groups)-{pref(n) for n in names});assert set(groups)>={pref(n) for n in names} and len(names)==17480
 with open(A/'membership.csv','w') as w: cw=csv.writer(w);cw.writerow('file,parent,split,old,old_id,first_new_id,ngt'.split(','));cw.writerows(rows)
 for s,d in dest.items():
  f=A/(s+'.json');f.write_text(json.dumps(d,separators=(',',':')));source[str(f)]=sha(f);assert len(d['categories'])==18
  support[s]=dict(parents=len(set(r[1] for r in rows if r[2]==s)),files=len(set(i['file_name'] for i in d['images'])),rows=len(d['images']),gt=len(d['annotations']),classes=C.Counter(b['category_id'] for b in d['annotations']),origin=C.Counter(r[3] for r in rows if r[2]==s));print(s,support[s],flush=True)
 (A/'split.json').write_text(json.dumps(dict(support=support,hashes=source),indent=2))

