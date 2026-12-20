"""Exploratory sensitivity to balanced task sets, DIOR. Python 3 and NumPy.
Full 20-name inference on padded 400, fixed dev and test images.
Each draw comprises 3 random partitions, with duplicate 5-sets rejected.
The result describes task design variation alone. No inference on new images.
"""
import numpy as np
from itertools import combinations
import json
ROOT=__import__('pathlib').Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'evidence/balanced_input.json').read_text(encoding='utf8'))
groups=np.array(data['groups'])-1
k=['lft','zs','itc','ota']
d=data['cells']['padded']
dev,test=[np.array([d[s][m] for m in k]).T for s in ['dev','test']]
assert dev.mean(0).argmax()==0
def select(g):
    y=dev[g].mean(axis=-2).argmax(axis=-1)
    z=test[g].mean(axis=-2)
    return y,np.take_along_axis(z,y[...,None],axis=-1)[...,0]
y,a=select(groups)
assert [k[j] for j in y]==d['choices']
assert (np.bincount(groups.ravel())==3).all()
universe=np.array(list(combinations(range(20),5)))
_,b=select(universe)
assert abs((a.mean()-test[:,3].mean())+0.131)<.0005
assert abs((b.mean()-test[:,3].mean())-.529)<.0005
rng=np.random.default_rng(20261220)
draws=[]
while len(draws)<100000:
    x=rng.permuted(np.broadcast_to(np.arange(20),(2000,3,20)),axis=2).reshape(-1,12,5)
    masks=np.sort((1<<x).sum(axis=2),axis=1)
    x=x[(np.diff(masks,axis=1)!=0).all(axis=1)]
    y,z=select(np.sort(x,axis=-1))
    draws.extend(z.mean(axis=-1))
v=np.array(draws[:100000])
print('NumPy',np.__version__,'n',len(v))
print('selected mean',a.mean(),b.mean(),v.mean(),'percentile',100*np.mean(v<=a.mean()+1e-10))
for j in [3,0]:
    ref=test[:,j].mean()
    print('reference',k[j],ref,'observed 12',a.mean()-ref,'census',b.mean()-ref,
          'negative fraction',np.mean(v<ref),'quantiles',np.quantile(v-ref,[.025,.5,.975]))


result={'analysis':'exploratory balanced task construction','seed':20261220,'draws':len(v),'numpy_version':np.__version__,'image_sampling':False,'new_inference':False,'selected_original12':float(a.mean()),'selected_census':float(b.mean()),'selected_recombined_mean':float(v.mean()),'original_percentile':100*float(np.mean(v<=a.mean()+1e-10)),'references':{}}
for j in [3,0]:
    ref=test[:,j].mean()
    result['references'][k[j]]={'fixed_ap':float(ref),'original12_gain':float(a.mean()-ref),'census_gain':float(b.mean()-ref),'recombined_mean_gain':float(v.mean()-ref),'negative_fraction':float(np.mean(v<ref)),'central95_task_design_range':np.quantile(v-ref,[.025,.975]).tolist()}
(ROOT/'evidence/balanced_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
