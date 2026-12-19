"""Generate supplementary tables and independently verify retained crossed AP."""
from pathlib import Path
import json,csv,itertools,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1];D=R/'evidence/cross';T=R/'revised';C=R/'evidence/sensitivity'
read=lambda p:json.loads(p.read_bytes())
r=read(D/'RESULTS.json');z=np.load(D/'crossed_ap.npz');curves=np.load(D/'curves.npz');extra=read(D/'extra_results.json');lock=read(D/'dev_lock.json')
models=['lft','zs','itc','ota'];modes=['padded','native400','lowres800']
names=dict(lft='L-ft',zs='ZS',itc='ITC',ota='OTA')
labels=dict(padded='Padded',native400='Crop',lowres800='Enlarged')
groups=[np.asarray(v)-1 for v in r['groups'].values()]
for f,h in read(D/'EXPORT.json')['hashes'].items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h
for f,k in [('PLAN.json','PLAN.sha256'),('dev_lock.json','dev_lock.sha256')]:assert hashlib.sha256((D/f).read_bytes()).hexdigest()==(D/k).read_text().strip()
for f,k in [('RESULTS.json','result_sha256'),('curves.npz','curves_sha256')]:assert hashlib.sha256((D/f).read_bytes()).hexdigest()==read(D/'COMPLETE.json')[k]
assert all(sum(i in g for g in groups)==3 for i in range(20))
def pick(x):return np.argmax(x>=x.max(-1,keepdims=True)-1e-10,axis=-1)
def est(x):return dict(point=float(x[0]),ci95=np.quantile(x[1:],[.025,.975]).tolist())
def check(x,v):np.testing.assert_allclose([x[0],*np.quantile(x[1:],[.025,.975])],[v['point'],*v['ci95']],rtol=0,atol=1e-9)
def fmt(v):return r'\('+f"{v['point']:+.3f}"+r'\ ['+f"{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}"+r']\)'
def tab(caption,label,spec,head,rows):
 return '\n'.join([r'\begin{table}[!htbp]\centering\footnotesize',r'\caption{'+caption+r'}\label{'+label+'}',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+spec+r'@{}}\toprule',head+r'\\\midrule',*rows,r'\bottomrule\end{tabular*}\end{table}'])+'\n\n'
checks=0;mr=[]
for m in modes:
 df=z['dev_'+m+'_fullclass'][0];tf=z['test_'+m+'_fullclass']
 for q in ['full','short']:
  d=np.stack([df[g].mean(0) for g in groups]) if q=='full' else z['dev_'+m+'_shortlists'][0]
  t=np.stack([tf[:,g].mean(1) for g in groups],1) if q=='full' else z['test_'+m+'_shortlists']
  cell=m+'_'+q;choice=pick(d);np.testing.assert_array_equal(choice,lock['decisions'][cell]['chosen'])
  selected=t[:,np.arange(12),choice];np.testing.assert_allclose(selected,curves[cell+'__selected'],rtol=0,atol=1e-9)
  defs={'global800_default':int(pick(z['dev_reference800'].mean(0))),'geometry_full_default':int(pick(df.mean(0))),'aggregate_default':int(pick(d.mean(0)))}
  for k,j in defs.items():
   assert j==lock['decisions'][cell][k]
   np.testing.assert_allclose(selected-t[:,:,j],curves[cell+'__gain_vs_'+k],rtol=0,atol=1e-9)
  for subset,ix in [('all12',np.arange(12)),('original4',np.arange(4)),('additional8',np.arange(4,12))]:
   for k,v in r['cells'][cell]['summaries'][subset].items():check(curves[cell+'__'+k][:,ix].mean(1),v);checks+=1
  for i,model in enumerate(models):mr.append(f"{labels[m]} & {20 if q=='full' else 5} & {names[model]} & {d[:,i].mean():.3f} & {t[0,:,i].mean():.3f}"+r'\\')
(T/'cross_model_means.tex').write_text('\n'.join(mr)+'\n')
cr=[]
for i,(k,ids) in enumerate(r['groups'].items()):
 vals=[names[r['cells'][m+'_'+q]['choices'][i]] for m in modes for q in ['full','short']]
 cr.append(str(i+1)+' & '+', '.join(map(str,ids))+' & '+' & '.join(vals)+r'\\')
(T/'cross_choices.tex').write_text('\n'.join(cr)+'\n')
# Full-query census computed from class AP rather than enumerating bootstrap inventories.
inv=np.asarray(list(itertools.combinations(range(20),5)));Q=np.zeros((len(inv),20));Q[np.arange(len(inv))[:,None],inv]=.2
census=[]
for m in modes:
 d=z['dev_'+m+'_fullclass'][0];t=z['test_'+m+'_fullclass'];choice=pick(d[inv].mean(1));scores=t[0][inv].mean(1)
 for b,j in [('global800',int(pick(z['dev_reference800'].mean(0)))),('geometry',int(pick(d.mean(0))))]:
  coef=Q.T@(np.eye(4)[choice]-np.eye(4)[j])/len(inv);x=np.einsum('bcm,cm->b',t,coef)
  v=next(v for v in extra['census'] if v['geometry']==m and v['baseline']==b)
  check(x,dict(point=v['gain'],ci95=v['ci95']))
  gains=scores[np.arange(len(inv)),choice]-scores[:,j]
  assert sum(choice!=j)==v['switches'] and sum((choice!=j)&(gains < -1e-10))==v['harmful']
  census.append(dict(geometry=m,baseline=b,default=names[models[j]],switches=v['switches'],harmful=v['harmful'],**est(x)))
(R/'census_verified.json').write_text(json.dumps(census,indent=2))
# Table fragments inserted by companion prose script.
blocks=[]
for m in modes:
 for q in ['full','short']:
  vals=[fmt(r['cells'][m+'_'+q]['summaries'][subset]['gain_vs_global800_default']) for subset in ['original4','additional8']]
  blocks.append(f"{labels[m]} & {20 if q=='full' else 5} & "+' & '.join(vals)+r'\\')
out=tab('The twelve matched five-category inventories and development choices. IDs follow Table~\\ref{tab:dior}. Within each geometry the columns give choices with twenty and five queried names. ITC and OTA denote ITC-OVAD and OTA-Det-L.','tab:crosschoices','rlrrrrrr',r' & & \multicolumn{2}{c}{Padded} & \multicolumn{2}{c}{Crop} & \multicolumn{2}{c}{Enlarged}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}List & Category IDs & 20 & 5 & 20 & 5 & 20 & 5',[r'\tabrows cross_choices.tex'])
out+=tab('Mean AP on the twelve matched inventories under each presentation and query. The twenty-name rows also equal the full-category mean because every category occurs three times. Five-name scores use separate inference for each inventory.','tab:crossmeans','lrlrr','Presentation & Names & Model & Development & Test',[r'\tabrows cross_model_means.tex'])
out+=tab('Selection gains over fixed OTA-Det-L for the original four and additional eight inventories. Each set has balanced category frequency, but the combinations and choices differ. Intervals condition on each set.','tab:crossblocks','lrll',r'Presentation & Names & Original four [95\% interval] & Additional eight [95\% interval]',blocks)
(T/'cross_tables.tex').write_text(out)
out=tab('Full-query census with four candidates. The baseline definitions use identical inventory-specific predictions and choices. All rows include unchanged inventories.','tab:crosscensus','lllrl',r'Presentation & Default rule & Default & Switches & Gain [95\% interval]',[f"{labels[v['geometry']]} & {'800 reference' if v['baseline']=='global800' else 'Actual geometry'} & {v['default']} & {v['switches']:,} & "+fmt(v)+r'\\' for v in census])
(T/'cross_census.tex').write_text(out)
def csvrows(f):
 with (C/f).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
nr=[]
for v in csvrows('candidate_pools.csv'):
 if 'lft' in v['pool']:continue
 pool='ZS + ITC' if v['pool']=='zs+itc' else 'ZS + ITC + OTA'
 e=dict(point=float(v['gain']),ci95=[float(v['ci_low']),float(v['ci_high'])])
 nr.append(f"{pool} & {v['side']} & {'800 ref.' if v['baseline']=='dev800' else 'Actual size'} & {names[v['default']]} & "+fmt(e)+r'\\')
(T/'cross_nolft.tex').write_text(tab('Exploratory selection without the DIOR fine-tuned checkpoint. Fixed defaults use development AP. Unknown upstream exposure remains for the other checkpoints.','tab:nolft','lrlll',r'Pool & Side & Default rule & Default & Gain [95\% interval]',nr))
nr=[];dnames={'full':'Full test','density_matched':'Reweighted test','density_bin_0':'At most 2','density_bin_1':'3 or 4','density_bin_2':'At least 5'}
for v in csvrows('density_summary.csv'):
 nr.append(f"{dnames[v['condition']]} & {int(v['images']):,} & {float(v['mean_lft']):.3f} & {float(v['mean_zs']):.3f} & "+r'\('+f"{float(v['original_rule_gain']):+.3f}"+r'\)\\')
(T/'cross_density.tex').write_text(tab('Target-count sensitivity under the original padded 400-pixel protocol. All rows evaluate the original L-ft/ZS development decisions. Subgroup and reweighted estimates have no new sampling intervals.','tab:densitycheck','lrrrr','Test condition & Images & L-ft AP & ZS AP & Selection gain',nr))
nr=[];geo=csvrows('geometry_by_class.csv')
for i in range(1,21):
 v=[next(v for v in geo if v['model']==m and int(v['category_id'])==i) for m in ['lft','itc']]
 vals=[r'\('+f"{float(t[k]):+.3f}"+r'\)' for k in ['crop_minus_padded','enlarged_minus_padded'] for t in v]
 nr.append(str(i)+' & '+v[0]['category']+' & '+' & '.join(vals)+r'\\')
assert sum(float(v['crop_minus_padded'])>0 for v in geo if v['model']=='lft')==17
assert all(float(v['crop_minus_padded'])<0 for v in geo if v['model']=='itc')
(T/'cross_geometry.tex').write_text(tab('Per-category test AP changes from the padded presentation with identical source content. ITC denotes ITC-OVAD.','tab:geometryclass','rlrrrr',r' & & \multicolumn{2}{c}{Crop minus padded} & \multicolumn{2}{c}{Enlarged minus padded}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}ID & Category & L-ft & ITC & L-ft & ITC',nr))
(R/'cross_verification.json').write_text(json.dumps(dict(status='PASS',summaries_and_intervals=checks,all_six_choices_reconstructed=True,three_baselines_reconstructed=True,census_rows=6,input_hashes_checked=True,no_training_or_inference=True),indent=2))
print('PASS',checks,'summaries and intervals, six census rows, six crossed cells')

