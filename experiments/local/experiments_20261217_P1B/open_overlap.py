from itc import *
train=root.parent.parent/'LAE-DINO/data/LAE-FOD/DIOR/JPEGImages-trainval'
t={p.stem for p in train.glob('*.jpg')};assert len(t)==11725
info={'local_trainval_stems':len(t),'train_list_source':str(train),'checkpoint_train_root':read('open_meta.json')['train_dior']}
for s,rel in [('dev','dev/images.json'),('test','test/geometry.json')]:
 assert sha(old/rel)==sealed(s+'/input.json')['files'][rel]
 ids=read(old/rel);stems={P(v[1]).stem for v in ids};assert len(stems)==len(ids)
 info[s]=dict(n=len(stems),id_overlap=len(stems&t),available_exact_sha_matches=sum(sha(train/v[1])==v[2] for v in ids if P(v[1]).stem in t),source=sha(old/rel))
print(info);store('open_overlap.json',info)
