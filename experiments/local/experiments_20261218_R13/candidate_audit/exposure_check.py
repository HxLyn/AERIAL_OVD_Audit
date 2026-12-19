from pathlib import Path as P
import os,json,hashlib,re,datetime
M=P('/opt/aerial-audit/models/uav-vln-p2');C=P('/opt/aerial-audit/LAE-DINO-clean');D=P('/opt/aerial-audit/LAE-DINO/data');print(datetime.datetime.now().astimezone().isoformat())
root=D/'LAE-FOD/DIOR'
audit=json.loads((M/'_meta/final-audit.json').read_bytes());print('audit',audit['expected_files'],audit['verified_files'],audit['errors'])
for row in audit['files']:
 if P(row['file']).name in ['OTA-Det-L.pth','dinov3_vits16_pretrain_lvd1689m-08c60483.pth','open_clip_model.safetensors']:
  q=M/row['file'];h=hashlib.sha256()
  with q.open('rb') as f:
   for v in iter(lambda:f.read(4194304),b''):h.update(v)
  print(row['file'],q.stat().st_size,h.hexdigest(),'MATCH',h.hexdigest()==row['sha256'] and q.stat().st_size==row['bytes'])
paths={'train':root/'DIOR_train.json','dev':root/'DIOR_val.json','lae':root/'processed_LAE-1M_DIOR_train.json','dev_eval':C/'_r5_20261213/canvas/400_800/val.json','test_eval':C/'_p1_20261217/canvas/400/val.json'}
ids={}
for k,q in paths.items():
 t=q.read_bytes();print(k,q,hashlib.sha256(t).hexdigest(),t[:170]);x=json.loads(t);rows=x['images'] if 'images' in x else x
 print(type(rows),len(rows),str(rows[0])[:180] if isinstance(rows,list) else str(list(rows.keys())[:4]))
 if isinstance(rows,list):
  s={P(v.get('file_name',v.get('filename',v.get('img_path','')))).stem for v in rows};ids[k]=s
  print(k,len(s),sorted(s)[:3],sorted(s)[-3:])
for k,v in ids.items(): print(k,{kk:len(v&vv) for kk,vv in ids.items()})
print('union',len(ids['train']|ids['dev_eval']|ids['test_eval']),'matches 1..23463',ids['train']|ids['dev_eval']|ids['test_eval']=={f'{i:05d}' for i in range(1,23464)})
print('conditional minimum',14730-len(ids['train']|ids['dev_eval']),'fraction',(14730-len(ids['train']|ids['dev_eval']))/len(ids['test_eval']))
import importlib.metadata as md
for d in M.parents[1].glob('anaconda3/envs/*/lib/python*/site-packages'):
 v={p.name for p in d.glob('*.dist-info') if p.name.startswith(('torch-','torchvision-','transformers-','open_clip_torch-','geomloss-','faster_coco_eval-','calflops-','datasets-','einops-'))}
 if v:print(d.parts[5],sorted(v))
