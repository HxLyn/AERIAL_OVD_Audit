import json, pathlib,hashlib
base=pathlib.Path(__file__).resolve().parents[3]/'OpenRSD_Ckpoint_pkl'
files=json.loads(pathlib.Path('results/public_files.json').read_bytes())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
needed={row['path'].split('/',2)[2]:row['size'] for row in files if 'MMR_AD_A08' not in row['path']}
print('Source:',base,'Expected:',len(needed),'files,',sum(needed.values()),'bytes')
if not base.is_dir():raise SystemExit('WAITING for manual Baidu download')
manifest={}
for f,n in needed.items():
 p=(base/f).resolve();assert p.is_relative_to(base) and not p.is_symlink()
 if not p.is_file() or p.stat().st_size!=n:print('MISSING or wrong size:',f);continue
 manifest[f]={'size':n,'sha256':sha(p)}
if len(manifest)!=len(needed):raise SystemExit('Incomplete; no upload')
with open('results/open_local.sha256.json','x') as f:json.dump(manifest,f,indent=2)
print('All requested sizes agree. Local fingerprints recorded; file integrity not authenticated by sizes alone.')
