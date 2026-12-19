from core import *
import re,shutil
L='1403ddd211eb63fcc072f355d3c37f803d1c13116c80cd49f3405d37d5588b9c'
def verify():
    assert sha('dev/lock.json')==L
    for p in ['dev/lock.json','dev/input.json']:
        for f,h in check(p)['files'].items():assert sha(f)==h,f
    assert read('xml.json')['valid']==124440 and not read('xml.json')['outside'] and not read('overlap.json')['contains_test']
    assert P('archive.ok').read_text()==D['test_zip_sha256_from_R6'];assert sha(S/'meta/test.txt')==D['test_ids_sha256']
    if read('overlap.json')['near']:
        assert P('screen_review.json').exists(),'review near matches before release';review=read('screen_review.json');assert review['sha']==sha('overlap.json') and review['release'] and review['notes']
def make(x):
    p=P('images')/x['file_name'];im=cv2.imread(str(p));assert im.shape==(x['height'],x['width'],3);row={}
    for u in scales:
        dest=canvas('test',u)/(p.stem+'.png');out,geo=geom(im,u)
        if not dest.exists():assert cv2.imwrite(str(dest),out,[cv2.IMWRITE_PNG_COMPRESSION,1])
        assert np.array_equal(cv2.imread(str(dest)),out);row[u]=[geo,sha(dest)]
    return [x['id'],p.name,sha(p),row]
def main():
    verify();assert not P('test/input.json').exists();gt=read(S/'ditest.json');images=gt['images'];assert len(images)==11738 and gt['categories']==cats and len(gt['annotations'])==124440
    for u in scales:canvas('test',u).mkdir(exist_ok=True,parents=True)
    for p in ('cfg','work'):P(p).mkdir(exist_ok=True)
    print(stamp(),'canvas start',flush=True);rows=[]
    with cf.ThreadPoolExecutor(10) as pool:
        for i,r in enumerate(pool.map(make,images)):
            rows.append(r)
            if i%1000==0:print(stamp(),i,flush=True)
    assert [(r[1][:-4],r[2]) for r in rows]==[(x[0],x[3]) for x in read('test.pixels.json')];save('test/geometry.json',rows)
    files=['dev/lock.json','dev/input.json','test/geometry.json','trainval.pixels.json','test.pixels.json','xml.json','overlap.json','audit.py','prepare.py','execute.py','evaluate.py','core.py','world.py','match.py','choose.py','design.json','ap.so','ap.cpp','fetch.py',str(S/'ditest.json'),str(S/'meta/Annotations.zip'),str(S/'meta/test.txt')]
    if P('screen_review.json').exists():files.append('screen_review.json')
    for u in scales:
        new=[dict(id=i['id'],width=800,height=800,file_name=P(i['file_name']).stem+'.png') for i in images];ann=[]
        for b in gt['annotations']:
            x,y,w,h=b['bbox'];W,H,nw,nh,l,t=rows[b['image_id']][3][u][0];box=[x*nw/W+l,y*nh/H+t,w*nw/W,h*nh/H];assert min(box)>=0 and min(box[2:])>0 and box[0]+box[2]<=800.0000001 and box[1]+box[3]<=800.0000001;ann.append(dict(b,bbox=box,area=box[2]*box[3]))
        f=canvas('test',u)/'val.json';save(f,dict(images=new,annotations=ann,categories=cats));files.append(str(f));assert len(list(f.parent.glob('*.png')))==11738
        for k in keys[:2]:
            tag=k+str(u);cfg=R/f'cfg/{tag}_800_test.py';s=cfg.read_text();assert s.count(str(canvas('dev',u))+'/')==1 and s.count(str(raw('dev',k,u)))==1
            src=s.replace(str(canvas('dev',u))+'/',str(canvas('test',u))+'/').replace(str(raw('dev',k,u)),str(raw('test',k,u)));src=re.sub('^work_dir = .*$',f'work_dir = {str(A/"work"/tag)!r}',src,flags=re.M);assert str(R) not in src and str(A/'work'/tag) in src;compile(src,'cfg','exec');p=P('cfg')/(tag+'.py');p.write_text(src);files.append(str(p))
    files.append(str(R/'r5text.py'));files.append(str(A.parent/'mmdetection_lae/tools/test.py'));verify();seal('test/input.json',dict(files={f:sha(f) for f in files},words=words,ids=ids,models=models,yolo=opts,dev_lock=L,expected_images=11738,gt=124440,geometry='Lanczos4, half up, gray 128, PNG verified',test_ap_seen=False))
if __name__=='__main__':main()
