from itc import *
import pickletools,pickle,torch,zipfile,io
paths=read('open_inputs.json')
ck=next(p for p in paths if p.endswith('.pth'))
sup=next(p for p in paths if 'DIOR_R_dota' in p)
assert sha(ck)==paths[ck]=='097585080a4c95f23370840da546acfdcb85093480454133ad2a34876cc20bd6'
assert sha(sup)==paths[sup]=='2110d4c329ff01995c71f0dde63351af322f1218101cbb7a391cad2ce21ac5f8'
class TextReader(pickle.Unpickler):
 def find_class(self,m,n):
  return {('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype}[m,n]
with open(sup,'rb') as fh:raw=TextReader(fh).load()
keys={k.lower().replace('-',' '):k for k in raw};assert set(keys)==set(words) and len(raw)==20
emb=np.stack([raw[keys[w]]['text_embeds'][:8] for w in words]);assert emb.shape==(20,8,768) and np.isfinite(emb).all()
# Only decode the tensor dictionary. Drop all training metadata beyond state_dict before weights_only loading.
with zipfile.ZipFile(ck) as z:
 assert z.testzip() is None
 key=next(n for n in z.namelist() if n.endswith('/data.pkl'));b=z.read(key);ops=list(pickletools.genops(b));idx=next(i for i,(op,a,_) in enumerate(ops) if a=='message_hub');assert ops[idx-1][0].name=='BUILD'
 cut=b[:ops[idx][2]]+b'u.';assert {a for op,a,_ in pickletools.genops(cut) if op.name=='GLOBAL'}=={'collections OrderedDict','torch._utils _rebuild_tensor_v2','torch FloatStorage','torch LongStorage'}
 buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w') as out:
  for n in z.namelist():out.writestr(n,cut if n==key else z.read(n))
 buf.seek(0);obj=torch.load(buf,map_location='cpu',weights_only=True)
assert set(obj)=={'meta','state_dict'};d=obj['state_dict'];assert all(torch.is_tensor(t) and torch.isfinite(t).all() for t in d.values())
config=obj['meta']['cfg'];dl=config.split('train_dataloader =')[-1].split('train_pipeline =')[0];assert 'DIOR_R_dota/train_val' in dl
print(len(d),list(d)[:3],list(d)[-3:],obj['meta']['epoch'],len(emb),emb.dtype)
with open('weights/open_state.pth','xb') as f:torch.save(d,f)
with open('weights/open_text.npy','xb') as f:np.save(f,emb,allow_pickle=False)
store('open_meta.json',dict(inputs=sha('open_inputs.json'),state=sha('weights/open_state.pth'),text=sha('weights/open_text.npy'),epoch=obj['meta']['epoch'],keys=len(d),classes=keys,phrases={w:raw[keys[w]]['texts'][:8] for w in words},config_sha=hashlib.sha256(config.encode()).hexdigest(),train_dior=[x.strip() for x in dl.splitlines() if 'DIOR_R_dota/' in x]))
