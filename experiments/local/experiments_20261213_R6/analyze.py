from score import *
import os
os.chdir(A);t=sys.argv[1]
if t.startswith('di'):
 ann=A/(t+'.json');h=[2,4,7,10,19];u=[4,9,10,18,19];result={}
 for side in (800,1280):
  tag=f'{t}_{side}';p=A/f'raw/{tag}.pkl';pool=[]
  for j in range(2):
   with open(A/f'raw/{t}{j}_{side}.pkl','rb') as f:pool.extend(pickle.load(f))
  pool.sort(key=lambda r:r['img_id']);assert all(r['img_id']==i for i,r in enumerate(pool))
  with p.open('wb') as f:pickle.dump(pool,f,protocol=4)
  del pool;score((tag,p,ann,None));info=json.load(open(A/f'stats/{tag}.json'));ap=info['100']['by_id'];assert all(x!=None for x in ap)
  mean=lambda ids:np.mean([ap[i-1] for i in ids]);gap=lambda ids:mean(ids)-mean(set(range(1,21))-set(ids));result[side]=dict(all=info['100']['ap'],H=gap(h),U=gap(u))
 print(result);(A/f'stats/{t}.json').write_text(json.dumps(result))
else:
 for side in [640,800,1280]:
  tag=f'{t}_{side}';score((tag,A/f'raw/{tag}.pkl',T,None))
