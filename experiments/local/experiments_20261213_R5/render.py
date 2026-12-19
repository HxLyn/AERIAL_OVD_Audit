import os,json,copy
from pathlib import Path
from mmengine.config import Config
A=Path(__file__).resolve().parent;R=A.parent
h=[2,4,7,10,19]; u=[4,9,10,18,19]; distract=[1,3,5,6,8]
queue=[]
def render(tag,s,ids=None,canvas=None,cap=1000000,alt=False):
 vis=tag.startswith('vis');dataset='visdrone' if vis else 'dior'
 cfg=Config.fromfile(f'configs/lae_dino/cfg_zs_{dataset}_lae1m.py'); dl=cfg.test_dataloader;ds=dl.dataset
 if vis:ds.data_root=str(A/'vis')+'/'
 if canvas:ds.update(data_root=str(A/'canvas'/f'{canvas}_{s}')+'/',ann_file='val.json',data_prefix=dict(img=''))
 full=ds.metainfo.classes;ids=ids or list(range(1,len(full)+1));words=[full[i-1] for i in ids]
 if alt:words=['pedestrian','people','bicycle','car','van','truck','tricycle','covered tricycle','bus','motorcycle']
 for step in ds.pipeline:
  if step.type=='FixScaleResize':step.scale=(s,cap if vis else 1600)
 assert ds.pipeline[-1].type=='PackDetInputs'
 ds.pipeline.insert(-1,dict(type='R5Text',words=words));cfg.custom_imports=dict(imports=['r5text'],allow_failed_imports=False)
 cfg.test_dataloader=dl;cfg.val_dataloader=copy.deepcopy(dl);cfg.test_evaluator=dict(type='DumpDetResults',out_file_path=str(A/'raw'/(tag+'.pkl')));cfg.val_evaluator=cfg.test_evaluator
 cfg.randomness=dict(seed=20261213);ck=R/'weights'/('lae_dino_swint_fintune_dior-e612b298.pth' if tag.startswith('lft') else 'lae_dino_swint_lae1m-28ca3a15.pth');cfg.load_from=str(ck)
 cfg.dump(str(A/'cfg'/(tag+'.py')));meta=dict(tag=tag,text=words,ids=ids,ann=str(Path(ds.data_root)/ds.ann_file),side=s,cap=cap if vis else 1600,ckpt=str(ck));(A/'cfg'/(tag+'.json')).write_text(json.dumps(meta));queue.append(tag)
for name,ids in [('full',None),('h',h),('u',u),('hd',sorted(h+distract)),('ud',sorted(u+distract))]:
 for s in [1280,800]:render(f'voc{name}_{s}',s,ids)
for s,cap,alt in [(1024,1600,False),(1024,1000000,False),(800,1000000,False),(1024,1000000,True)]:render(('visalt' if alt else 'vis'+str(cap))+'_'+str(s),s,cap=cap,alt=alt)
for c in [400,800,560]:
 for s in [1024,800]:
  for model in ['zs','lft']:render(f'{model}{c}_{s}',s,canvas=c)
assert len(set(queue))==26
(A/'queue.txt').write_text('\n'.join(queue)+'\n')
