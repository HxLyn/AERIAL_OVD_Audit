from split import *
import math,time
os.chdir(A)
rows=list(csv.DictReader(open('membership.csv')));cats={c['name'].replace(' ','-'):c['id'] for c in json.load(open(D/'DOTAv2_val.json'))['categories']};dataset=C.defaultdict(list);files=C.defaultdict(list)
for s in ['train','val']:
 d=json.load(open(s+'.json'));names={i['id']:i['file_name'] for i in d['images']}
 for g in d['annotations']:
  x,y,w,h=g['bbox'];dataset[names[g['image_id']]].append((g['category_id'],x,y,w,h))
for r in rows:files[r['parent']].append(r['file'])
parents=[];tiles=[];meta={};ds={}
def read(b):
 g=None;source=None;labels=set()
 for l in b.decode('utf-8-sig').splitlines():
  if l.startswith('gsd:'):
   try:g=float(l[4:].strip())
   except ValueError:pass
  if l.startswith('imagesource:'):source=l.split(':',1)[1].strip()
  v=l.split()
  if len(v)>=9 and v[8] in cats:labels.add((cats[v[8]],*map(float,v[:8])))
 return g,source,labels
for s in ['train','val']:
 f=raw('1.5',s); assert hashlib.md5(f.read_bytes()).hexdigest()==dict(train='0da97e5623a87d7bec22e75f6978dbce',val='85bf945788784cf9b4f1c714453178fc')[s];ds[str(f)]=sha(f)
 with tarfile.open(f) as t:
  for m in t:
   if m.name.endswith('.txt'):meta[Path(m.name).stem]=(s,t.extractfile(m).read())
for s in ['val','train']:
 with tarfile.open(raw('2.0',s)) as t:
  for m in t:
   if not m.name.endswith('.txt'):continue
   p=Path(m.name).stem;v15,b=meta.get(p,(None,b''));g,source,old=read(b);_,_,poly=read(t.extractfile(m).read());agree=len(old & poly);quality=agree/max(1,len(old));ok=(v15==s and g is not None and math.isfinite(g) and g>0 and agree>0 and quality>=0.95)
   lut=C.defaultdict(list)
   for c,*pts in poly:
    x=pts[::2];y=pts[1::2];lut[(c,max(x)-min(x),max(y)-min(y))].append((min(x),min(y)))
   cnt=0
   for n in files[p]:
    a=set(dataset[n]);interior=[(c,x,y,w,h) for c,x,y,w,h in a if min(x,y)>1 and max(x+w,y+h)<1022];votes=C.Counter()
    for c,x,y,w,h in interior:
     for u,v in lut[(c,w,h)]:votes[(u-x,v-y)]+=1
    wins=votes.most_common(2);(dx,dy),num=wins[0] if wins else ((None,None),0);other=wins[1][1] if len(wins)>1 else 0
    pts=[(x+w/2,y+h/2) for c,x,y,w,h in interior if num and (x+dx,y+dy) in lut[(c,w,h)]];span=max([max(f)-min(f) for f in zip(*pts)]+[0]);strong=(num>=3 and num>2*other and span>=64 and num>=.8*len(interior) and min(dx,dy)>=0);cnt+=strong
    tiles.append([n,p,s,len(a),len(interior),dx,dy,num,other,span,int(strong),g if ok and strong else None])
   parents.append([p,s,len(files[p]),source,g,len(old),len(poly),agree,quality,int(ok),cnt])
 print(s,'parents',len(parents),'reliable',sum(x[-2] for x in parents),'tiles',len(tiles),'strong',sum(x[-2] for x in tiles),'gsd',sum(x[-1]!=None for x in tiles),flush=True)
for f,h,data in [('parents','parent,split,tiles,source,v15_gsd,v15_count,v20_count,identical_polygons,fraction,valid_gsd,strong_tiles',parents),('geometry','file,parent,split,gt,interior,xoffset,yoffset,agree,runnerup,span,native_verified,gsd',tiles)]:
 with open(f+'.csv','w') as out:w=csv.writer(out);w.writerow(h.split(','));w.writerows(sorted(data))
assert len(tiles)==17480;Path('gsd_sources.json').write_text(json.dumps(ds));print('done')
