import json,pathlib,os
from pathlib import Path as P
a=P('ckpts/ViT-B-16-SigLIP2-512')
b=P('compat_siglip')
b.mkdir(exist_ok=True)
for f in a.glob('*.json'):
 if f.name!='tokenizer.json' and not (b/f.name).exists():(b/f.name).symlink_to(f.resolve())
d=json.load(open(a/'tokenizer.json'))
m=d['model']['merges']
print(m[:3],d['post_processor'])
assert all(len(pair)==2 and all(' ' not in v for v in pair) for pair in m)
d['model']['merges']=[' '.join(pair) for pair in m]
json.dump(d,open(b/'tokenizer.json','w'),ensure_ascii=False)
