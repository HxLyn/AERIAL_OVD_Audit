from pathlib import Path as P
import json,hashlib,sys,csv,os,subprocess,time,importlib.metadata as md,concurrent.futures as cf
from datetime import datetime
import numpy as np,cv2
cv2.setNumThreads(1)
A=P.cwd();R=A.parent/'_r5_20261213';S=A.parent/'_r6_20261213';I=A.parent.parent/'LAE-DINO/data/LAE-FOD/DIOR'
def read(p):return json.loads(P(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for buf in iter(lambda:f.read(4194304),b''):h.update(buf)
    return h.hexdigest()
def stamp():return datetime.now().astimezone().isoformat()
def save(p,obj):
    p=P(p);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,allow_nan=False));temp.replace(p)
def seal(p,obj):
    p=P(p);assert not p.exists();save(p,dict(at=stamp(),**obj));p.with_suffix('.sha256').write_text(sha(p)+'  '+str(p)+'\n');print(stamp(),p,sha(p),flush=True)
def check(p):
    assert sha(p)==P(p).with_suffix('.sha256').read_text().split()[0];return read(p)
D=read('design.json');scales=D['content'];models=D['models_tie_order'];keys=['lft','zs','yolo'];ids=list(range(1,21));base=read(I/'DIOR_val.json');cats=base['categories'];words=[next(c['name'] for c in cats if c['id']==i) for i in ids];ypt=A.parent/'yolov8s-worldv2.pt';clip=P.home()/'weights/clip/ViT-B-32.pt'
opts=dict(imgsz=800,conf=0.001,iou=0.7,max_det=300,agnostic_nms=False,half=False,augment=False,device=0,save=False,verbose=False,rect=False,batch=8)
def canvas(split,u):return R/f'canvas/{u}_800' if split=='dev' else A/f'canvas/{u}'
def raw(split,k,u):return R/f'raw/{k}{u}_800.pkl' if split=='dev' and k!='yolo' else A/split/(k+str(u)+('.json' if k=='yolo' else '.pkl'))
def geom(im,u):
    h,w=im.shape[:2];m=max(h,w);nw,nh=[(2*v*u+m)//(2*m) for v in (w,h)];l=(800-nw)//2;t=(800-nh)//2
    a=im if m==u else cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LANCZOS4)
    return cv2.copyMakeBorder(a,t,800-nh-t,l,800-nw-l,cv2.BORDER_CONSTANT,value=(128,)*3),[w,h,nw,nh,l,t]
def devcheck():
    assert sha('seal.json')=='e2b0c7f0fed7876c3c6e053a8604ad07c0f5cf2185f6926b73358f5da866abd9'
    for name,h in read('seal.json')['sha256_under_submission'].items():
        if P(name).name in ('design.json','inventory.json','PROTOCOL.md','dior_ap.csv','dior_registry.csv'):assert sha(P(name).name)==h
    assert len(base['images'])==586 and len(base['annotations'])==3379
    old={r['tag']:r for r in csv.DictReader(open('dior_registry.csv'))};files={};checks={}
    for k,model in zip(keys,models):
        pt=ypt if k=='yolo' else P(read(R/f'cfg/{k}800_800.json')['ckpt']);files[str(pt)]=sha(pt);assert files[str(pt)]==D['weights_sha256'][model]
        if k=='yolo':continue
        for u in scales:
            tag=f'{k}{u}_800';row=old[tag];cfg=R/f'cfg/{tag}_test.py';m=read(R/f'cfg/{tag}.json');gt=canvas('dev',u)/'val.json';g=read(gt)
            assert m['text']==words and m['ids']==ids and P(m['ckpt'])==pt and m['ann']==str(gt) and files[str(pt)]==row['checkpoint_sha256'] and 'max_per_img=300' in cfg.read_text()
            assert g['categories']==cats and [(x['id'],x['file_name']) for x in g['images']]==[(x['id'],P(x['file_name']).stem+'.png') for x in base['images']]
            assert len(g['annotations'])==3379
            for b,c in zip(g['annotations'],base['annotations']):
                assert all(b[i]==c[i] for i in ('id','category_id','image_id')) and np.allclose(b['bbox'],np.array(c['bbox'])*u/800+([(800-u)//2]*2+[0,0]),rtol=0,atol=1e-9)
            for f,col in [(cfg,'config'),(raw('dev',k,u),'prediction'),(gt,'gt')]:
                files[str(f)]=sha(f);assert files[str(f)]==row[col+'_sha256'],(f,col)
            checks[tag]=row
    print('verified exports',len(checks),flush=True)
    bert=I.parents[2]/'weights/bert-base-uncased';assert bert.is_dir();files[str(clip)]=sha(clip);assert files[str(clip)]=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
    for p in [*bert.glob('*'),R/'r5text.py',I/'DIOR_val.json',R/'canvas.sha',P('core.py'),P('world.py'),P('design.json')]:
        if p.is_file():files[str(p)]=sha(p)
    original={P(p).name:h for h,p in (line.split() for line in (R/'canvas.sha').read_text().splitlines())}
    def one(x):
        p=I/'JPEGImages-trainval'/x['file_name'];im=cv2.imread(str(p));assert im.shape==(800,800,3) and sha(p)==original[p.name];row=[x['id'],p.name,original[p.name]]
        for u in scales:
            f=canvas('dev',u)/(p.stem+'.png');out,geo=geom(im,u);assert np.array_equal(cv2.imread(str(f)),out);row.extend([geo,sha(f)])
        return row
    with cf.ThreadPoolExecutor(6) as pool:save('dev/images.json',list(pool.map(one,base['images'])))
    files['dev/images.json']=sha('dev/images.json');assert md.version('pycocotools')=='2.0.8'
    seal('dev/input.json',dict(files=files,legacy=checks,ids=ids,words=words,yolo=opts,dino='LAEDINOHead top300; R5Text, no added NMS',cv=cv2.__version__,versions={i:md.version(i) for i in ['ultralytics','torch','torchvision','numpy','pycocotools']},dino_versions=subprocess.check_output(['/opt/conda/envs/lae/bin/python','-m','pip','list','--format=json','--disable-pip-version-check'],text=True)))
if __name__=='__main__':devcheck()

