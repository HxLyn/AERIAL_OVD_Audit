from split import *
import re
R=A.parent; manifest={};assert json.load(open(A/'screen.json'))==[]
for f,h in json.load(open(A/'split.json'))['hashes'].items():assert sha(f)==h
for s,old in [(1,'20261030'),(2,'s2_20261106')]:
 for d,recipe in enumerate(['base','scale1024']):
  name=f'd{d}s{s}';o=R/f'work_dirs/dota_{recipe}_32ep_gdino_{old}/s0';src,=o.glob('*.py');t=src.read_text();assert 'groundingdino_swint_ogc_mmdet-822d7e9d.pth' in t and f'seed={20261029+s}' in t and 'resume = False' in t
  t=t.replace(str(o),str(A/'work'/name)).replace(str(D/'DOTAv2_val.json'),str(A/'val.json')).replace("'DOTAv2_val.json'",repr(str(A/'val.json'))).replace("'processed_DOTAv2_train.json'",repr(str(A/'train.json'))).replace('val_interval=1)','val_interval=32)').replace("save_best='auto'",'save_best=None').replace('logger=dict(interval=50','logger=dict(interval=20')
  assert t.count(str(A/'train.json'))==3 and 'val_interval=32' in t and 'DOTAv2_val.json' not in t
  dest=A/f'cfg/{name}.py';
  if not dest.exists():dest.write_text(t)
  assert dest.read_text()==t
  manifest[name]=dict(source=str(src),source_hash=sha(src),config_sha=sha(dest),seed=20261029+s)
  for side in [640,800,1280]:
   tt,n=re.subn(r'scale=\(\s*(?:800|1024),\s*(?:1333|1600),\s*\),\s*type=\x27FixScaleResize\x27',f"scale=({side},1333), type='FixScaleResize'",t);assert n>=2,n
   import runpy
   path=A/f'cfg/{name}_{side}.py';path.write_text(tt)
   x=runpy.run_path(str(path));y=runpy.run_path(str(R/f'_r5_20261213/cfg/{name}_{side}.py'))
   pipe=lambda z:z['test_dataloader']['dataset']['datasets'][0]['pipeline']
   assert x['model']==y['model'] and pipe(x)==pipe(y) and pipe(x)[1]['scale']==(side,1333)
   manifest[name][str(side)]=sha(path)
(A/'train_manifest.json').write_text(json.dumps(manifest,indent=2));print(manifest)
