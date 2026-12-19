from split import *
import numpy as np,ctypes as ct,time
os.chdir(A);fn=ct.CDLL(str(A/'ap.so')).sample;fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
rec=np.linspace(0,1,101);legacy=sys.argv[1]=='old';root=A.parent/'_r5_20261213' if legacy else A;out=A/('old' if legacy else 'new');out.mkdir(exist_ok=True);rng=np.random.default_rng(20261213)
rows={i['file']:i for i in csv.DictReader(open('geometry.csv'))};ds=json.load(open(D/'DOTAv2_val.json' if legacy else A/'val.json'));images=sorted(ds['images'],key=lambda i:i['id']);N=len(images);assert [i['id'] for i in images]==list(range(N));gg=[rows[i['file_name']] for i in images];p=np.array([r['parent'] for r in gg]);g=np.array([float(i['gsd'] or 'nan') for i in gg]);ng=np.zeros((18,N),int);sizes=[[] for i in images]
for b in ds['annotations']:
 i=b['image_id'];ng[b['category_id']-1,i]+=1;sizes[i].append(np.sqrt(b['area']))
good=np.isfinite(g);lo,hi=np.quantile(list(dict(zip(p[good],g[good])).values()),[1/3,2/3]); masks={'full':np.ones(N,bool),'missing':~good,'fine':g<=lo,'mid':(g>lo)&(g<=hi),'coarse':g>hi}; names=['fine','mid','coarse'];density=ng.sum(0);med=np.median(density[good]);groups={};summary={};common=np.ones(18,bool);sensitivity=np.ones(18,bool)
for key in names:
 for suff,mk in [('low',density<=med),('high',density>med)]:masks[key+'_'+suff]=masks[key]&mk
for k,m in masks.items():
 ix=np.nonzero(m)[0];cl,idx=np.unique(p[m],return_inverse=True);sp=np.array([len(set(p[m&(j>0)])) for j in ng]);num=ng[:,m].sum(1);a=np.concatenate([sizes[i] for i in ix]);summary[k]=dict(tiles=len(ix),parents=len(cl),gt=int(num.sum()),counts=num.tolist(),support=sp.tolist(),density=float(np.median(density[m])),sqrt_area=float(np.median(a)),gsd=np.quantile(g[m],[0,.5,1]).tolist() if np.isfinite(g[m]).all() else None)
 if k in names:common&=(sp>=5)&(num>=20)
 if '_' in k:sensitivity&=(sp>=3)&(num>=10)
 reps=2000 if k=='full' or k in names else 0;W=np.ones((1+reps,len(ix)),np.uint8)
 if reps:W[1:]=rng.multinomial(len(cl),np.full(len(cl),1/len(cl)),size=reps)[:,idx]
 groups[k]=(ix,W);print(k,len(ix),len(cl),num.sum(),flush=True)
fixed=np.array(summary['full']['support'])>=10
meta=dict(lower=lo,upper=hi,median_density=med,common=(np.where(common)[0]+1).tolist(),density_classes=(np.where(sensitivity)[0]+1).tolist(),supported=(np.where(fixed)[0]+1).tolist(),groups=summary);(out/'design.json').write_text(json.dumps(meta,indent=1));print('design',lo,hi,meta['common'],meta['density_classes'],flush=True)
with open(out/'strata.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','file','parent','stratum','gt','gsd','input640','input800','input1280']);
 for i,r in enumerate(gg):w.writerow([i,r['file'],p[i],next(k for k in names+['missing'] if masks[k][i]),density[i],r['gsd'],*[g[i]*1024/u if good[i] else '' for u in [640,800,1280]]])
if sys.argv[-1]=='design':sys.exit()
def calc(t):
 path=out/(t+'.npz');src=root/'stats'/t;info=json.load(open(str(src)+'.json'));z=dict(np.load(str(src)+'.npz'));np.testing.assert_array_equal(z['ngt'],ng);np.testing.assert_array_equal(z['imgs'],np.arange(N));res={}
 for cap in [100,300]:
  for k,(ix,W) in groups.items():
   if cap==300 and k!='full':continue
   X=np.empty((18,len(W)));inv=np.full(N,-1);inv[ix]=np.arange(len(ix))
   for j in range(18):
    a=z[f'c{j+1}_{cap}'];a=np.ascontiguousarray(a[:,inv[a[0]]>=0],dtype=np.uint16);a[0]=inv[a[0]];b=np.ascontiguousarray(ng[j,ix],dtype=np.int32);fn(a.shape[1],*W.shape,*[v.ctypes.data for v in [a,b,W,rec,X[j]]])
   if k=='full':np.testing.assert_allclose(X[:,0],info[str(cap)]['by_id'],atol=1e-8,rtol=0)
   res[k+str(cap)]=X.T
 np.savez_compressed(path,**res);print(time.ctime(),t,'OK',flush=True)
for t in ([f'd{d}s{s}' for s in [1,2] for d in [0,1]] if legacy else [sys.argv[2]]):
 for u in (800,1280,640):calc(t+'_'+str(u))
if not legacy and t!='d1s2':sys.exit()
end=2 if legacy else int(t[-1]);raw={(d,s,u):dict(np.load(out/f'd{d}s{s}_{u}.npz')) for d in [0,1] for s in range(1,end+1) for u in [640,800,1280]}
with open(out/f'contrasts_s{end}.csv','w') as f:
 w=csv.writer(f);w.writerow('subset,classes,seeds,metric,value,valid,reps,lo,hi'.split(','))
 for k in raw[0,1,640]:
  opts={'common':common} if '_' not in k else {'density_common':sensitivity}
  if k.startswith('full'):opts.update(all=np.ones(18,bool),supported=fixed)
  for typ,mask in opts.items():
   if not mask.any():continue
   for seed in ([1,2,0] if end==2 else [1]):
    G={u:np.mean([raw[1,s,u][k][:,mask]-raw[0,s,u][k][:,mask] for s in range(1,end+1) if seed in (0,s)],axis=(0,2)) for u in [640,800,1280]}
    for metric,y in [('G640',G[640]),('G800',G[800]),('G1280',G[1280]),('J640',G[1280]-G[640]),('J800',G[1280]-G[800])]:
     idx=np.isfinite(y[1:]);v=y[1:][idx];ci=np.quantile(v,[.025,.975]) if len(v)>=1900 else ['',''];w.writerow([k,typ,seed or 'mean',metric,y[0],len(v),len(idx),*ci])
print('complete',flush=True)
