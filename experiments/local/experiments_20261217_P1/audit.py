from core import *
import collections as C,zipfile,xml.etree.ElementTree as ET
meta=S/'meta';idx={s:(meta/f'{s}.txt').read_text().split() for s in ('train','val','test')};tv=idx['train']+idx['val'];te=idx['test'];assert len(tv)==11725 and len(te)==11738 and len(set(tv+te))==23463 and sha(meta/'test.txt')==D['test_ids_sha256']
def xml():
    z=zipfile.ZipFile(meta/'Annotations.zip');mp={w:i for w,i in zip(words,ids)};old=C.defaultdict(C.Counter);devnames={x['id']:P(x['file_name']).stem for x in base['images']}
    for b in base['annotations']:old[devnames[b['image_id']]][(b['category_id'],*b['bbox'])]+=1
    ex={}
    for name in ['DIOR_train','DIOR_val','processed_DIOR_train','processed_LAE-1M_DIOR_train']:
        stems={P(x['file_name']).stem for x in read(I/(name+'.json'))['images']};ex[name]=[len(stems),len(stems.intersection(te)),len(stems.intersection(devnames.values()))];assert stems.issubset(set(tv))
    diff={};invalid=[];out=[];odd=[]
    for split,stems in [('dev',list(devnames.values())),('test',te)]:
        images=[];anns=[];total=0
        for j,n in enumerate(stems):
            root=ET.fromstring(z.read(n+'.xml'));w,h=[int(root.findtext('size/'+k)) for k in ('width','height')];images.append(dict(id=j,file_name=n+'.jpg',width=w,height=h));cur=C.Counter()
            if split=='test' and (w,h)!=(800,800):odd.append([n,w,h])
            for obj in root.findall('object'):
                c=mp[obj.findtext('name').lower().replace('-',' ')];x,y,a,b=[int(float(obj.findtext('bndbox/'+k))) for k in ('xmin','ymin','xmax','ymax')];box=[x,y,a-x,b-y];cur[(c,*box)]+=1;total+=1
                if min(box[2:])<=0:
                    invalid.append([split,n,c,x,y,a,b]);continue
                if min(x,y)<0 or a>w or b>h:out.append([split,n,c,x,y,a,b,w,h])
                anns.append(dict(id=total,image_id=j,category_id=c,bbox=box,area=(a-x)*(b-y),iscrowd=0))
            if split=='dev' and cur!=old[n]:diff[n]=[list((cur-old[n]).elements()),list((old[n]-cur).elements())]
        if split=='dev':
            for u in scales:
                ann=[]
                for g in anns:
                    x,y,w,h=[v*u/800 for v in g['bbox']];p=(800-u)//2;ann.append(dict(g,bbox=[x+p,y+p,w,h],area=w*h))
                save(f'dev/official{u}.json',dict(images=read(canvas('dev',u)/'val.json')['images'],annotations=ann,categories=cats))
        else:
            assert dict(images=images,annotations=anns,categories=cats)==read(S/'ditest.json')
    save('xml.json',dict(exposure=ex,invalid=invalid,outside=out,odd=odd,dev_delta=diff,raw=total,valid=len(anns),hash=sha(meta/'Annotations.zip')));print(stamp(),ex,'dev changes',len(diff),'invalid',invalid,'outside',out[:3],len(out),'nonstandard',len(odd),flush=True)
    assert len(diff)==9 and not out and len(odd)==19 and total==124443 and len(anns)==124440

def scan(row):
    p,w,h=row;buf=p.read_bytes();im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
    if im is None:return [p.stem,None]
    y,x=im.shape[:2];g=cv2.cvtColor(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY);v=cv2.dct(g.astype(np.float32))[:8,:8].ravel();ph=np.packbits(v>np.median(v)).tobytes().hex()
    return [p.stem,x,y,hashlib.sha256(buf).hexdigest(),hashlib.sha256(im).hexdigest(),ph,not w or (x,y)==(w,h)]
def audit(part):
    if part=='trainval':
        jobs=[(I/'JPEGImages-trainval'/(n+'.jpg'),None,None) for n in tv]
    else:
        assert P('archive.ok').read_text()==D['test_zip_sha256_from_R6']==sha('test.zip');assert {x.stem for x in P('images').glob('*.jpg')}==set(te)
        jobs=[(P('images')/i['file_name'],i['width'],i['height']) for i in read(S/'ditest.json')['images']]
    with cf.ThreadPoolExecutor(10) as pool:r=list(pool.map(scan,jobs))
    errors=[a for a in r if not a[-1]];save(part+'.pixels.json',r);print(stamp(),part,len(r),'errors',len(errors),errors[:2],flush=True);assert not errors

def overlap():
    a=read('trainval.pixels.json');b=read('test.pixels.json');assert [i[0] for i in a]==tv and [i[0] for i in b]==te and all(i[-1] for i in a+b)
    seen={};dups={}
    for j,key in [(3,'file'),(4,'pixel')]:
        for i in a+b:seen.setdefault((key,i[j]),[]).append(i[0])
        dups[key]=[v for (k,h),v in seen.items() if k==key and len(v)>1]
    lookup=np.array([bin(i).count('1') for i in range(256)],dtype=np.uint8);aa=np.array([int(x[5],16) for x in a],dtype=np.uint64);near=[]
    for x in b:
        hd=lookup[(aa^np.uint64(int(x[5],16))).view('u1').reshape(-1,8)].sum(1)
        near.extend([[a[j][0],x[0],int(hd[j])] for j in np.flatnonzero(hd<=5)])
    cross=[v for v in dups['pixel'] if set(v).intersection(te)];save('overlap.json',dict(duplicates=dups,contains_test=cross,screen='DCT 8x8 on 32x32 gray, median threshold, Hamming <=5; not proof of identity',near=near));print(stamp(),'duplicate groups',len(dups['pixel']),'involving test',len(cross),cross[:5],'near',len(near),near[:5],flush=True);assert not cross
if __name__=='__main__':
    if sys.argv[1]=='dev':xml();audit('trainval')
    else:audit('test');overlap()
