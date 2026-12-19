import os,re,datetime,pathlib,json,subprocess
from pathlib import Path as P
print('time',datetime.datetime.now().astimezone().isoformat())
C=P('/opt/aerial-audit/LAE-DINO-clean')
for root in [C/'_r13_20261218_v3',C/'_r13_short_20261218_v3',C/'_r13_yoloe_eval_20261218_v1']:
 print(root.name, [q.name for q in root.glob('FAILURE*')],(root/'COMPLETE.json').exists(),(root/'controller.log').read_text()[-700:])
print('lyn dirs',os.listdir('/opt/aerial-audit/user/lyn'))
print('envs',os.listdir('/opt/conda/envs'))
for d,dirs,fs in os.walk('/opt/aerial-audit/user/lyn',followlinks=False):
 dirs[:]=[v for v in dirs if v not in ('.git','node_modules','__pycache__','JPEGImages','train2017','val2017','images','JPEGImages-trainval','JPEGImages-test')]
 for f in dirs+fs:
  if re.search(r'(^ota[-_]?det|otamix|dior[-_]?rsvg|owlv2|siglip2|cross.view|lae.1m|^rsvg|^dior$|^lae.dataset)',f,re.I):
   p=P(d)/f; print('asset',p,p.stat().st_size if p.is_file() else 'DIR')
for folder in [P('/opt/aerial-audit/LAE-DINO/data/LAE-FOD/DIOR'),C/'_p1_20261217/dev',C/'_p1_20261217/test']:
 if folder.exists():print(folder,[str(q.name) for q in folder.iterdir()][:60])
