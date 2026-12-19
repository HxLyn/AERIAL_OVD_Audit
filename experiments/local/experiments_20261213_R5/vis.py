import zipfile,subprocess,concurrent.futures,json,hashlib,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
url='https://huggingface.co/datasets/HoangTrungNguyen/VisDrone2019_training/resolve/main/processed/visdrone2019_det_coco.zip'
start=1947468805
with zipfile.ZipFile('central.zip') as z:
 ix=z.infolist(); first=ix[8085].header_offset+start
assert all(i.filename.startswith('images/val/') for i in ix[8085:]) and len(ix)==8633
def get(pair):
 a,b=pair; data=subprocess.check_output(['curl','-fsSL','--max-time','210','--retry','3','--max-filesize',str(b-a),'-r',f'{a}-{b-1}',url]);assert len(data)==b-a
 with open('val.sparse.zip','r+b') as f:f.seek(a);f.write(data)
 print(a,b,hashlib.sha256(data).hexdigest(),flush=True)
with open('val.sparse.zip','wb') as f:f.seek(start);f.write(Path('central.zip').read_bytes())
w=8388608
with concurrent.futures.ThreadPoolExecutor(5) as p:list(p.map(get,[(6162523,6722037)]+[(a,min(start,a+w)) for a in range(first,start,w)]))
old=Path('../../OVOD-maintenance-20261201');sizes={r['path']:r['bytes'] for r in json.load(open(old/'visdrone_deletion_inventory.json'))['files']}
with zipfile.ZipFile('val.sparse.zip') as z:
 for i in ix[2:4]+ix[8085:]:
  n=i.filename;assert n in sizes and sizes[n]==i.file_size and not Path(n).is_absolute() and '..' not in Path(n).parts;z.extract(n,'vis')
assert json.load(open('vis/conversion_manifest.json'))==json.load(open(old/'visdrone_conversion_manifest.json'))
a=json.load(open('vis/annotations/val.json'));assert len(a['images'])==548 and len(a['annotations'])==38759
print(a['categories'],a['images'][0],a['annotations'][0]);Path('vis.ready').touch()
