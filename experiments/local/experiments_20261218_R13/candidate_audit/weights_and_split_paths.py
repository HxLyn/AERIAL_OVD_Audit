from pathlib import Path as P
import os,json,hashlib,re,datetime
M=P('/opt/aerial-audit/models/uav-vln-p2');C=P('/opt/aerial-audit/LAE-DINO-clean');D=P('/opt/aerial-audit/LAE-DINO/data');print(datetime.datetime.now().astimezone().isoformat())
for q in [M,M/'OTA-Det',M/'OTA-Det/ckpts',M/'_meta',D,D/'LAE-FOD/DIOR',C/'data']:
 if q.exists():print(q,[v.name for v in q.iterdir()][:55])
for q in [M/'_meta/DOWNLOADS_COMPLETE',M/'_meta/final-audit.json',M/'_meta/sha256sum-final.txt']:
 if q.is_file():
  t=q.read_text();print(q,t[:280],[s[:250] for s in t.splitlines() if 'OTA-Det-L.pth' in s or 'errors' in s])
for q in [M/'OTA-Det/ckpts/OTA-Det-L.pth',M/'OTA-Det/ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',M/'ViT-B-16-SigLIP2-512/open_clip_model.safetensors']:
 if q.is_file():
  h=hashlib.sha256()
  with q.open('rb') as f:
   for v in iter(lambda:f.read(4194304),b''):h.update(v)
  print(q,q.stat().st_size,h.hexdigest(),h.hexdigest() in (M/'_meta/sha256sum-final.txt').read_text() if (M/'_meta/sha256sum-final.txt').exists() else 'no final sha')
for d,dirs,files in os.walk(D):
 dirs[:]=[v for v in dirs if not ('image' in v.lower() or v.startswith('JPEG'))]
 for f in files:
  if f.endswith(('.json','.jsonl','.txt','.pkl','.csv')) and ('DIOR' in d or 'lae' in f.lower() or '1m' in f.lower() or 'rsvg' in d.lower() or 'dior' in f.lower()): print(P(d)/f,(P(d)/f).stat().st_size)
for q in (C/'_r5_20261213/canvas/400_800/val.json',C/'_p1_20261217/canvas/400/val.json'):
 print(q,json.loads(q.read_bytes())['images'][:2])
import importlib.metadata as md
for lib in ['torch','torchvision','transformers','open_clip_torch','faster-coco-eval','datasets','geomloss','calflops','einops']:
 try:print(lib,md.version(lib))
 except md.PackageNotFoundError:print(lib,'not found')
