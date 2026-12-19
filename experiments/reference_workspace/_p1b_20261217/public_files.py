from listing import *
for f in files:
 if f['isdir'] and f['path'].count('/')<7:files.extend(listing(f['path']))
 else:print(f['path'],f['size'],f.get('md5'),bool(f.get('dlink')),flush=True)
with open('public_files.json','w') as fp:json.dump([{k:f.get(k) for k in ['path','size','md5']} for f in files if not f['isdir']],fp)
