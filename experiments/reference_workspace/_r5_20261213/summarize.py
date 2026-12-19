"""Run with Python + NumPy. No model or pickle deserialization required."""
from pathlib import Path
import numpy as np, json, csv,sys,hashlib
A=Path(__file__).resolve().parent
E=A/'evidence' if (A/'evidence').is_dir() else A
O=A/'tables';O.mkdir(exist_ok=True)
S=E/'stats';B=E/'bootstrap'
def load(p):return json.loads(p.read_text())
def meta(t):return load(S/(t+'.json'))
def write(name,rows):
 with (O/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ci(x,sl=slice(1,None)):
 a=x[sl];assert a.size==2000;v=a[np.isfinite(a)];q=np.percentile(v,[2.5,97.5]);return dict(point=x[0],lo=q[0],hi=q[1],valid=len(v),missing=len(a)-len(v))
def boot(t,cap=100):
 with np.load(B/(t+'.npz')) as z:x=z[f'ap{cap}']
 np.testing.assert_allclose(x[0],meta(t)[str(cap)]['by_id'],atol=1e-8,rtol=0);return x
seeds=[20261030,20261031,'mean'];sides=[640,800,1280];caps=[100,300]
dtags=[f'd{d}s{s}_{j}' for d in [0,1] for s in [1,2] for j in sides];extra='d1s1_1152'
def gap(data):
 r={}
 for side in sides:
  gs=[data[f'd1s{s}_{side}']-data[f'd0s{s}_{side}'] for s in (1,2)]
  r['G'+str(side)]=np.stack([*gs,(gs[0]+gs[1])/2])
 for a in [640,800]:r[f'J{a}_1280']=r['G1280']-r['G'+str(a)]
 return r
out=[];loss=[];dboot={cap:{t:boot(t,cap) for t in dtags+[extra]} for cap in caps}
for unit,sl in [('prefix',slice(3,2003)),('tile',slice(2003,None))]:
 base=dboot[100][dtags[0]][sl];missing=np.isnan(base)
 for k,c in enumerate(meta(dtags[0])['text']):loss.append(dict(unit=unit,id=k+1,name=c,missing=missing[:,k].sum(),total=2000))
 for cap in caps:
  for x in dboot[cap].values():assert np.array_equal(np.isnan(x[sl]),missing)
 for categories in ('all18_complete','fixed16','available'):
  def reduce(x):
   if categories=='fixed16':return x[:,[k not in [16,18] for k in range(1,19)]].mean(1)
   if categories=='available':return np.nanmean(x,axis=1)
   return x.mean(1)
  for cap in caps:
   g=gap({t:reduce(dboot[cap][t]) for t in dtags})
   for key,arr in g.items():
    for seed,row in zip(seeds,arr):out.append(dict(unit=unit,categories=categories,cap=cap,seed=seed,contrast=key,**ci(row,sl)))
  for t in dtags+[extra]:
   x=reduce(dboot[300][t])-reduce(dboot[100][t]);out.append(dict(unit=unit,categories=categories,cap='300-100',seed=seeds[int(t[3])-1],contrast=t,**ci(x,sl)))
write('dota_paired',out);write('dota_missing',loss)
rows=[];sup=load(E/'support.json');v={t:load(E/'strata'/(t+'.json')) for t in dtags}
for axis in ['prefix','pixel','box']:
 names=[axis+'_found',axis+'_not_found'];common=np.min([sup[n]['gt_counts'] for n in names],0)>0
 for subset in names:
  z=sup[subset]
  for cap in caps:
   vals={t:np.array(v[t][subset][str(cap)],float)[common].mean() for t in dtags};gg=gap(vals)
   for j,seed in enumerate(seeds):rows.append(dict(subset=subset,cap=cap,seed=seed,n=z['n'],prefixes=z['prefixes'],all_gt=z['gt'],gt_common=np.array(z['gt_counts'])[common].sum(),n_common=sum(common),ids='|'.join(map(str,np.where(common)[0]+1)),**{k:x[j] for k,x in gg.items()}))
write('dota_strata',rows)
rows=[];details=[]
for t in dtags+[extra]+[f'y{y}_{j}' for y in [800,1152] for j in [800,1024,1280]]:
 m=meta(t);a=m['100'];b=m['300'];rows.append(dict(tag=t,ap100=a['ap'],ap300=b['ap'],gain=b['ap']-a['ap'],n=m['n'],images_at_300=m['at300'],image_category_over100=m['over100']))
 for k,name in enumerate(meta(dtags[0])['text']):details.append(dict(tag=t,id=k+1,name=name,ap100=a['by_id'][k],ap300=b['by_id'][k],gain=b['by_id'][k]-a['by_id'][k],over100=m['dense'][k],candidates=m['candidates'][k]))
write('cap',rows);write('cap_categories',details)
trace=[]
for j in range(23):
 x=meta(f'r4_{j:02d}');trace.append(dict(file=x['file'],sha=x['sha'],diff100=x['diff100'],diff300=x.get('diff300','')));assert abs(x['diff100'])<5.01e-7 and abs(x.get('diff300',0))<5.01e-7
write('r4_replay',trace)
cal=[]
for j,t in [(14,'d0s1_800'),(15,'d1s1_800'),(21,'d0s1_1280'),(22,'d1s1_1280'),(0,'vocfull_800'),(3,'vocfull_1280')]:
 old=meta(f'r4_{j:02d}');new=meta(t);err=np.max(np.abs(np.array(old['100']['by_id'])-new['100']['by_id']));cal.append(dict(tag=t,old=old['100']['ap'],new=new['100']['ap'],max_class_abs_error=err,gt_match=old['gtsha']==new['gtsha']))
write('calibration',cal)
lines=[json.loads(x) for x in (S/'oracle.jsonl').read_text().splitlines()];sc={r['key']:r['ap'] for r in lines if 'key' in r};rows=[]
for r in lines:
 if 'added' not in r:continue
 a=sc[str(r['gate'])+'_'+r['added']];rows.append(dict(**r,base=sc['base'],ap=a,gain=a-sc['base']))
assert len(rows)==21;write('oracle',rows)
parts=[];voc=[];cats=[];groups={'h':[2,4,7,10,19],'u':[4,9,10,18,19]};diff={}
for side in (800,1280):
 full=boot(f'vocfull_{side}');gaps={}
 for name,ids in groups.items():
  ii=np.array(ids)-1;gaps[name]=full[:,ii].mean(1)-np.delete(full,ii,axis=1).mean(1)
  for cond,short in [('full','full'),('target',name),('plus5',name+'d')]:
   t=f'voc{short}_{side}';m=meta(t);assert set(ids)<=set(m['ids']);a=boot(t)[:,ii].mean(1);delta=a-full[:,ii].mean(1);diff[name,cond,side]=delta
   voc.append(dict(group=name,condition=cond,side=side,ap5=a[0],ar5=np.array(m['100']['ar'])[ii].mean(),candidates5=np.array(m['candidates'])[ii].sum(),**ci(delta)))
   for i in ii:cats.append(dict(group=name,condition=cond,side=side,id=i+1,name=meta('vocfull_800')['text'][i],ap=m['100']['by_id'][i],ar=m['100']['ar'][i],candidates=m['candidates'][i]))
 gaps['h-u']=gaps['h']-gaps['u']
 for k,x in gaps.items():parts.append(dict(side=side,contrast=k,overall=full[0].mean(),**ci(x)))
write('partition',parts);write('vocabulary',voc);write('vocab_categories',cats)
write('vocab_interaction',[dict(group=k,condition=c,**ci(diff[k,c,1280]-diff[k,c,800])) for k in groups for c in ('target','plus5')])
if '--partial' in sys.argv:sys.exit(0)
rows=[]
for model in ['zs','lft']:
 for content in (400,560,800):
  a,b=[boot(f'{model}{content}_{side}').mean(1) for side in [800,1024]];rows.append(dict(model=model,content=content,ap800=a[0],ap1024=b[0],**ci(b-a)))
write('canvas',rows)
vis=[t for t in (E/'queue.txt').read_text().splitlines() if t.startswith('vis')];assert len(vis)==4
rows=[];cats=[];va=[]
for t in vis:
 m=meta(t);a=boot(t).mean(1);va.append(a);rows.append(dict(tag=t,shapes=str(m['shapes']),ap50=m['100']['ap50'],ar=np.mean(m['100']['ar']),**ci(a)))
 for i,name in enumerate(m['text']):cats.append(dict(tag=t,id=i+1,name=name,ap=m['100']['by_id'][i],ar=m['100']['ar'][i],candidates=m['candidates'][i]))
write('vis',rows);write('vis_categories',cats);write('vis_paired',[dict(test=vis[a],ref=vis[b],**ci(va[a]-va[b])) for a,b in [(1,0),(1,2),(3,1)]])
print('Tables checked:',len(list(O.glob('*.csv'))))
