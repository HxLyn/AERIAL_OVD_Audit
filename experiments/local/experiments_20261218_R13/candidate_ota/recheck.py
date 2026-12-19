"""Run from candidate_ota after extracting both evidence bundles into verified/."""
from pathlib import Path
import hashlib, json, itertools, csv
import numpy as np
p=Path(__file__).resolve().parent/'verified'
def read(n):return json.loads((p/n).read_bytes())
def h(n):return hashlib.sha256((p/n).read_bytes()).hexdigest()
for n in ['PLAN','dev_lock']:
 assert h(n+'.json')==(p/(n+'.sha256')).read_text().strip()
for n in ['adapter.py','candidate.py','controller.py','freeze.py','prepare_tokens.py']:
 assert h(n)==read('PLAN.json')['code'][n]
assert h('candidate_results.json')==read('COMPLETE.json')['result']==read('summary.json')['result']
assert h('paired_ap.npz')==read('summary.json')['paired_ap']
d=read('dev_lock.json')['decisions']
r=read('summary.json')['data']
m=read('PLAN.json')['models_tie_order']
ap=np.load(p/'paired_ap.npz')
q=np.array(list(itertools.combinations(range(20),5)))
assert q.tolist()==read('dev_lock.json')['inventories']
names=read('dev/ota400.ok')['words']
def choose(x):return np.argmax(x>=x.max(axis=-1,keepdims=True)-1e-10,axis=-1)
def check(vec,point,ci):
 np.testing.assert_allclose([vec[0],*np.percentile(vec[1:],[2.5,97.5])],[point,*ci],rtol=0,atol=1e-8)
rows=[];table=[]
for u in (400,800):
 dev=ap[f'dev{u}'][0];test=ap[f'test{u}']
 assert test.shape==(2001,20,5)
 for split,n in [('dev',586),('test',11738)]:
  f=read(f'{split}/ota{u}.ok')
  assert len(f['covered'])==n and len(set(x[0] for x in f['covered']))==n
  assert f['words']==names
  assert all(i+[0]*(64-len(i))==j for i,j in zip(read('reference_tokens.json'),f['tokens']))
  score=read(f'{split}/ota{u}.score.json')
  assert score['prediction']==f['sha'] and score['n']==n and f['plan']==h('PLAN.json')
  np.testing.assert_allclose(score['ap'],ap[f'{split}{u}'][0,:,4],rtol=0,atol=1e-8)
 by_list=dev[q].mean(1);held=test[0][q].mean(1)
 gap=test[:,:,4].mean(1)-test[:,:,0].mean(1)
 ref=r[f'ota_minus_lft_{u}']
 check(gap,ref['point'],ref['ci95'])
 gains={}
 for count in (4,5):
  k=f'{count}_{u}'
  default=int(choose(ap['dev800'][0,:,:count].mean(0)))
  ch=choose(by_list[:,:count])
  assert default==d[k]['default'] and ch.tolist()==d[k]['chosen']
  change=held[np.arange(len(q)),ch]-held[:,default]
  assert int((change < -1e-10).sum())==r[k]['harmful']
  def policy(c,mask):
   # Aggregate selected class occurrences per model, including repetitions across lists.
   ids=q[mask]
   out=np.zeros(2001)
   for j in range(5):
    cnt=np.bincount(ids[c[mask]==j].ravel(),minlength=20)
    out+=test[:,:,j]@cnt
   return out/ids.size
  allq=np.ones(len(q),bool)
  gains[count]=policy(ch,allq)
  check(gains[count]-test[:,:,default].mean(1),r[k]['gain'],r[k]['ci95'])
  if count==4:old=ch
 diag=r[f'diagnostic_{u}'];sel=ch==4
 assert int(sel.sum())==diag['ota_selected']
 for key,vec in [('expanded_vs_four_choices',gains[5]-gains[4]),('expanded_vs_original_default',gains[5]-test[:,:,0].mean(1)),('selected_vs_original_default',policy(ch,sel)-policy(np.zeros_like(ch),sel)),('selected_vs_four_choices',policy(ch,sel)-policy(old,sel))]:
  check(vec,diag[key]['point'],diag[key]['ci95'])
 for i,classes in enumerate(q):
  rows.append([u,'|'.join(names[j] for j in classes),m[old[i]],m[ch[i]],by_list[i,4]-by_list[i,old[i]],held[i,4]-held[i,0],held[i,ch[i]]-held[i,old[i]],change[i]])
 for i,name in enumerate(names):
  table.append([u,name,dev[i,0],dev[i,4],test[0,i,0],test[0,i,4],test[0,i,4]-test[0,i,0]])
 print(u, 'four and five policy AP',gains[4][0],gains[5][0], 'OTA preferred',sel.sum(), 'OTA test best',diag['test_best'][4])
for file,header,values in [('decisions.csv','pixels inventory four_choice five_choice dev_ota_minus_four_choice test_ota_minus_lft test_five_minus_four test_five_minus_ota',rows),('class_ap.csv','pixels class dev_lft dev_ota test_lft test_ota test_ota_minus_lft',table)]:
 with (p.parent/file).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(header.split());w.writerows(values)
print('Verified both pools, all choices and paired intervals.')
