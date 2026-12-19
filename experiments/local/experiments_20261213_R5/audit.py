from pathlib import Path
import json,hashlib,csv,collections,re,datetime,pickle,numpy as np
from PIL import Image
A=Path(__file__).resolve().parent
load=lambda f:json.loads(f.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,rows):
 with (A/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pairs(path):return {p:h for h,p in (line.strip().split('  ',1) for line in path.read_text().splitlines())}
def go():
 weights={Path(k).resolve():v for k,v in pairs(A/'inputs.sha').items()};reg=[];tokens=load(A/'tokens.json');visrows=[];geom=[]
 for t in [f'd{d}s{s}_{j}' for d in [0,1] for s in [1,2] for j in (640,800,1280)]+(A/'queue.txt').read_text().splitlines():
  status=A/'status'/t;assert status.read_text().strip()=='0';paths=pairs(status.with_suffix('.sha'));m=load(A/'stats'/(t+'.json'));p=Path(m['file']);g=Path(m['ann']);assert p==A/'raw'/(t+'.pkl')
  assert sha(p)==paths[str(p)]==m['sha'] and sha(g)==m['gtsha'];assert m['invalid']==m['ignore']==m['crowd']==0 and m['at300']==m['images']
  log=(A/'logs'/(t+'.log')).read_text(errors='replace');cmd=next(x.lstrip('+ ') for x in log.splitlines() if ' tools/test.py ' in x);cfg,ck=map(Path,cmd.split()[2:4]);assert sha(cfg)==paths[str(cfg)] and ck in weights
  data=pickle.loads(p.read_bytes());tm={};shapes=collections.Counter();maxscore=[];scales=[]
  for x in data:
   h,w=x['ori_shape'];u,v=x['img_shape'];scale=x['scale_factor'];assert np.allclose([v/w,u/h],scale,atol=1e-6)
   bb=np.asarray(x['pred_instances']['bboxes']);s=np.asarray(x['pred_instances']['scores']);assert np.isfinite(bb).all() and np.isfinite(s).all() and bb.min()>=-1e-3 and (bb[:,2:]<=[w+.01,h+.01]).all()
   assert len(bb)==len(s)==len(x['pred_instances']['labels'])==300 and (s[:-1]>=s[1:]).all()
   if t in tokens:
    assert len(x['token_positive_map'])==len(m['ids']);tm[str(x['token_positive_map'])]=1
   if t.startswith('vis'):
    i=x['img_id'];shapes[(h,w,u,v)]+=1;maxscore.append(float(s.max()));scales.append((i,h,w,u,v))
  if t in tokens:assert len(tm)==1
  if t.startswith('vis'):
   mat=np.load(A/'stats'/(t+'.npz'));ids=list(mat['imgs']);ng=mat['ngt'];counts=np.zeros((10,len(ids)),int)
   for c in range(10):
    ii,bits=mat[f'c{c+1}_100'];counts[c]=np.bincount(ii,weights=bits&1,minlength=len(ids))
   assert (ng>=counts).all()
   for k,x in enumerate(data):
    i,h,w,u,v=scales[k];ix=ids.index(i);f=Path(x['img_path']);assert Image.open(f).size==(w,h)
    visrows.append(dict(tag=t,id=i,file=f.name,ori=f'{h}x{w}',input=f'{u}x{v}',gt=ng[:,ix].sum(),tp50=counts[:,ix].sum(),top_score=maxscore[k],top_label=int(x['pred_instances']['labels'][0])+1))
   for shape,n in shapes.items():geom.append(dict(tag=t,shape=str(shape),n=n,median_top_score=np.median(maxscore),none_at_50=sum(counts.sum(0)==0)))
  d=t.startswith('d');hist=re.search(r'bbox_mAP_copypaste: ([.0-9]+)',log);assert d==bool(hist)
  reg.append(dict(tag=t,origin='rerun',exit=0,completed=datetime.datetime.fromtimestamp(status.stat().st_mtime).astimezone().isoformat(),side=t.split('_')[-1],trainseed=(20261029+int(t[3]) if d else ''),pred=str(p),pred_sha=m['sha'],gt=str(g),gt_sha=m['gtsha'],gt_shift=m['gt_shift'],checkpoint=str(ck),ck_sha=weights[ck],cfg=str(cfg),cfg_sha=paths[str(cfg)],command=cmd,eval=m['evaluator'],image_count=m['images'],export_per_image=300,token_count=tokens[t]['n_tokens'] if t in tokens else '',label_ids='|'.join(map(str,m['ids'])),token_map=next(iter(tm),''),log_mAP=hist.group(1) if d else '',scope='target5_only' if t.startswith('voc') and 'full' not in t else 'all',ap100=m['100']['ap'] if not t.startswith('voc') or 'full' in t else ''))
  print(t,'verified',flush=True)
 assert len(reg)==38;write('r5_registry.csv',reg);write('vis_images.csv',visrows);write('vis_geometry.csv',geom)
if __name__=='__main__':go()
