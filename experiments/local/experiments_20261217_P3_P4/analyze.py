from pathlib import Path
import csv, json, sys, hashlib, platform, os
import numpy as np
os.chdir(Path(__file__).resolve().parent)
R=Path('results');E=Path('../review/R9_TWO_SEEDS_20261217/evidence');H=Path('../R9_preview_20261215_seed1/evidence');new=E/'new'
read=lambda f:json.loads(f.read_bytes());sha=lambda b:hashlib.sha256(b).hexdigest()
assert (new/'strata.csv').read_bytes()==(H/'new/strata.csv').read_bytes();D=read(new/'design.json');assert D==read(H/'new/design.json')
print(platform.python_version(),np.__version__)
rows=list(csv.DictReader(open(new/'strata.csv'))); gt=dict(np.load(R/'gt.npz'));boxes=gt['boxes'];assert boxes.shape==(139607,6)
names=read(E/'stats/d0s1_800.json')['text']; p=np.array([r['parent'] for r in rows]); g=np.array([r['stratum'] for r in rows]);dens=gt['all'].sum(0);linked=g!='missing';low=dens<=16
assert np.array_equal(dens,[int(r['gt']) for r in rows]);assert np.median(dens[linked])==D['median_density']==16
assert np.array_equal(gt['all'],sum(gt[k] for k in 'SML'))
assert np.array_equal(gt['all'],np.load(E/'stats/d0s2_800.npz')['ngt'])
C8=D['density_classes'];C9=D['common'];C16=D['supported'];thirds=['fine','mid','coarse'];N=len(rows);assert N==4033
masks={'full':np.ones(N,bool),'linked':linked,'missing':~linked,**{k:g==k for k in thirds}}
for k in thirds:
    masks[k+'_low']=(g==k)&low;masks[k+'_high']=(g==k)&~low
assert [len(set(p[masks[k+'_low']])&set(p[masks[k+'_high']])) for k in thirds]==[22,44,33]
print('linked/unlinked shared parents',len(set(p[linked])&set(p[~linked])))

def save(f,records):
    with open(f+'.csv','w',newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def support(y):return np.array([len(set(p[v>0])) for v in y])

def describe(k,y,m):
    t=y.sum(0);return dict(group=k,tiles=int(m.sum()),parents=len(set(p[m])),gt=int(t.sum()),median_boxes=float(np.median(t[m])),pct_le16=100*low[m].mean())
summary=[];detail=[];supports={};rng=np.random.default_rng(20261213);absent={};hs=read(H/'draw_hashes.json');log=(R/'p3.log').read_text()
for k in ['full',*thirds]:
    m=masks[k];cl,idx=np.unique(p[m],return_inverse=True);n=len(cl);draw=rng.multinomial(n,np.full(n,1/n),size=2000)
    assert sha(draw.astype('<i8').tobytes())==hs[k];W=np.ones((2001,len(idx)),np.uint8);W[1:]=draw[:,idx];assert sha(W.tobytes()) in log
    if (R/'p4.log').exists():assert sha(W.tobytes()) in (R/'p4.log').read_text()
    for j in ([k,'linked','missing','S','M','L'] if k=='full' else [k,k+'_low',k+'_high']):
        mask=masks.get(j,m);y=gt[j] if j in ('S','M','L') else gt['all']*mask
        counts=y.sum(1);sp=support(y);supports[j]=(counts,sp)
        if j in D['groups']:
            assert np.array_equal(counts,D['groups'][j]['counts']) and np.array_equal(sp,D['groups'][j]['support'])
        if j in masks:summary.append(describe(j,y,mask))
        hit=np.array([np.bincount(idx,weights=v[m],minlength=n)>0 for v in y],float);absent[j]=draw.astype(float)@hit.T==0
        for c in range(18):detail.append(dict(group=j,id=c+1,category=names[c],boxes=counts[c],parents=sp[c],draws_absent=int(absent[j][:,c].sum())))
save('support',detail);save('groups',summary)
assert all(min(supports[k][0][np.array(C8)-1])>=10 and min(supports[k][1][np.array(C8)-1])>=3 for k in masks if '_' in k)
valid={k:[c for c in C16 if supports[k][0][c-1]>=20 and supports[k][1][c-1]>=10] for k in 'SML'}
print('area support',valid)
P4='--p4' in sys.argv
A={}; checks=0
for s in (1,2):
    for d in (0,1):
        for u in (640,800,1280):
            t=f'd{d}s{s}_{u}';old=dict(np.load(new/(t+'.npz')));mats={k:old[k+'100'] for k in ['full',*thirds]}
            mats.update(dict(np.load(R/f'p3/{t}.npz')))
            if P4 and u!=640:
                assert t+' VERIFIED' in (R/'logs'/t).read_text();mats.update(dict(np.load(R/f'p4/{t}.npz')))
            for k,a in mats.items():
                ix=np.array(valid.get(k,C8 if '_' in k else C9 if k in ['linked','missing'] else list(range(1,19))))-1
                assert a.shape==(2001,18) and np.array_equal(np.isnan(a[1:,ix]),absent[k][:,ix]),(t,k)
                if k+'100' in old:
                    np.testing.assert_allclose(a[0,ix],old[k+'100'][0,ix],atol=1e-8,rtol=0);checks+=len(ix)
            A[d,s,u]=mats
print('AP point checks',checks,'and all draw missingness passed')

def get(k,u):return np.stack([A[1,s,u][k]-A[0,s,u][k] for s in [1,2]])
def ci(v):
    z=v[1:];z=z[np.isfinite(z)];return [v[0],len(z),*(np.quantile(z,[.025,.975]) if len(z)>=1900 else ('',''))]
contrasts=[];perclass=[];loo=[]
def add(group,label,cs,weights,sides=(640,800,1280)):
    ix=np.array(cs)-1;values={f'G{u}':sum(w*get(k,u)[:,:,ix] for k,w in weights.items()) for u in sides}
    for u in sides[:-1]:values[f'J{u}']=values['G1280']-values[f'G{u}']
    for metric,arr in values.items():
        for seed,z in zip(['1','2','mean'],[arr[0],arr[1],arr.mean(0)]):
            v,n,l,h=ci(z.mean(1));contrasts.append(dict(set=group,comparison=label,category_ids=' '.join(map(str,cs)),seed=seed,metric=metric,estimate=v,complete=n,lo=l,hi=h))
            if metric=='J800':
                for i,c in enumerate(cs):
                    x,r,lo,hi=ci(z[:,i]);perclass.append(dict(set=group,comparison=label,seed=seed,id=c,category=names[c-1],estimate=x,complete=r,lo=lo,hi=hi))
                    if len(cs)>1:loo.append(dict(set=group,comparison=label,seed=seed,removed=c,J=np.delete(z[0],i).mean()))
            if metric=='J800' and seed=='mean':print(group,label,round(v,3),n,*(round(a,3) if a!='' else '-' for a in (l,h)))
add('C16','full',C16,{'full':1})
for k in ['linked','missing',*thirds]:add('C9',k,C9,{k:1})
add('C9','linked-missing',C9,{'linked':1,'missing':-1});add('C9','coarse-fine',C9,{'coarse':1,'fine':-1})
for k in thirds:
    for suf in ('','_low','_high'):add('C8',k+suf,C8,{k+suf:1})
    add('C8',k+'_high-low',C8,{k+'_high':1,k+'_low':-1})
for suf in ('','_low','_high'):add('C8','coarse-fine'+suf,C8,{'coarse'+suf:1,'fine'+suf:-1})
add('C8','interaction',C8,{'coarse_high':1,'fine_high':-1,'coarse_low':-1,'fine_low':1})
lookup={(r['set'],r['comparison'],r['seed']):r for r in contrasts if r['metric']=='J800'}
for key,expected in [(('C9','coarse-fine','1'),[-.134,-1.890,2.005]),(('C16','full','mean'),[3.586,2.969,4.195]),(('C8','coarse-fine_low','1'),[-.951]),(('C8','coarse-fine_high','1'),[2.016]),(('C9','linked','1'),[2.776])]:
    r=lookup[key];np.testing.assert_allclose([r[k] for k in ['estimate','lo','hi'][:len(expected)]],expected,atol=.00051,rtol=0)
if P4:
    for pair in ['SM','ML','SL','SML']:
        cs=[c for c in C16 if all(c in valid[k] for k in pair)];print(pair,cs)
        if not cs:continue
        for k in pair:add(pair,k,cs,{k:1},(800,1280))
        for i,k in enumerate(pair):
            for j in pair[i+1:]:add(pair,k+'-'+j,cs,{k:1,j:-1},(800,1280))
save('contrasts',contrasts);save('class_J',perclass);save('leave_one_out',loo)

# Pixel-domain diagnostics. Clipped dimensions are descriptive only, not substituted in scoring.
ids=boxes[:,0].astype(int);xy=boxes[:,2:4];wh=boxes[:,4:];size=np.sqrt(wh.prod(1))*800/1024
visible=np.maximum(0,np.minimum(1024,xy+wh)-np.maximum(0,xy));clipped=np.sqrt(visible.prod(1))*800/1024
bin_id=lambda a:np.searchsorted([32,96],a,side='right')
print('out of tile GT',int((clipped!=size).sum()),'bin switches if clipped',int((bin_id(clipped)!=bin_id(size)).sum()))
for i,k in enumerate('SML'):
    sel=bin_id(size)==i;cnt=np.zeros((18,N),int);np.add.at(cnt,(ids[sel]-1,boxes[sel,1].astype(int)),1);assert np.array_equal(cnt,gt[k]);print(k,sel.sum())
classrows=[];J=get('full',1280)[:,0]-get('full',800)[:,0]
for c in range(1,19):
    ok=ids==c;v=size[ok];a,b,h=np.quantile(v,[.25,.5,.75]);j1,j2=J[:,c-1]
    classrows.append(dict(id=c,category=names[c-1],C16=c in C16,gt=len(v),p25_800=a,median800=b,p75_800=h,median1280=1.6*b,pct_small=100*(v<32).mean(),pct_outside=100*(clipped[ok]!=v).mean(),visible_median800=np.median(clipped[ok]),J_seed1=j1,J_seed2=j2,J_mean=(j1+j2)/2))
save('class_size',classrows)
# Average ranks including ties; leave-one-category-out recomputes the ranks.
def rank(x):return (x[:,None]>x).sum(1)+.5*(x[:,None]==x).sum(1)
cor=[]
for feature in ('median800','visible_median800','pct_small'):
    for seed in ('seed1','seed2','mean'):
        for drop in [0,*C16]:
            t=[r for r in classrows if r['C16'] and r['id']!=drop];x,y=[np.array([r[k] for r in t]) for k in (feature,'J_'+seed)];rho=np.corrcoef(rank(x),rank(y))[0,1]
            cor.append(dict(feature=feature,seed=seed,removed=drop or '',n=len(t),rho=rho))
        sub=[r['rho'] for r in cor[-16:]];print(feature,seed,'rho',round(cor[-17]['rho'],3),'LOO',round(min(sub),3),round(max(sub),3))
save('spearman',cor)
if P4:
    ap_rows=[]
    for pair in ['SM','ML','SL','SML']:
        ix=np.array([c-1 for c in C16 if all(c in valid[k] for k in pair)])
        for k in pair:
            for seed in ('1','2','mean'):
                for d in (0,1):
                    ap={u:np.mean([A[d,s,u][k][:,ix] for s in (1,2) if seed in ('mean',str(s))],axis=(0,2)) for u in [800,1280]}
                    v,n,l,h=ci(ap[1280]-ap[800]);ap_rows.append(dict(set=pair,bin=k,seed=seed,recipe='D'+str(d),AP800=ap[800][0],AP1280=ap[1280][0],change=v,complete=n,lo=l,hi=h))
    save('area_AP',ap_rows)
print('PASS', 'P3+P4' if P4 else 'P3+class diagnostics')
# Post-plan composition diagnostic on the original cells, not an additional AP subset.
composition=[]
for k,mask in masks.items():
    for label,cs in [('all',list(range(1,19))),('C8',C8)]:
        sel=mask[boxes[:,1].astype(int)]&np.isin(ids,cs);v=size[sel];f=bin_id(v)
        composition.append(dict(group=k,classes=label,boxes=len(v),median800=np.median(v),small=(f==0).sum(),medium=(f==1).sum(),large=(f==2).sum(),pct_small=100*(f==0).mean(),pct_small_vehicle=100*(ids[sel]==11).mean(),pct_small_class_equal=100*np.mean([(size[sel&(ids==c)]<32).mean() for c in cs if (sel&(ids==c)).any()])))
save('composition',composition)
if P4:
    switches=[]
    for pair in ['SM','ML','SL','SML']:
        ix=np.array([c-1 for c in C16 if all(c in valid[k] for k in pair)])
        for k in pair:
            gap=[get(k,u)[:,:,ix].mean(2) for u in (800,1280)]
            for s in ('1','2','mean'):
                a,b=[v.mean(0) if s=='mean' else v[int(s)-1] for v in gap];ok=np.isfinite(a[1:])&np.isfinite(b[1:]);flip=(a[1:]<0)&(b[1:]>0)
                switches.append(dict(set=pair,bin=k,seed=s,G800=a[0],G1280=b[0],J=b[0]-a[0],D0_to_D1=int((ok&flip).sum()),complete=int(ok.sum())))
    save('area_switches',switches)
