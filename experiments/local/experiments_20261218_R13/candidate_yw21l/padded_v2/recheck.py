"""Verify the paired experiment with a second implementation, including original S choices."""
from pathlib import Path as P
import itertools,csv,numpy as np, json, hashlib
root=P(__file__).resolve().parent
p=root/'verified'
def read(s):return json.loads((p/s).read_bytes())
def sha(f):return hashlib.sha256((p/f).read_bytes()).hexdigest()
for row in (p/'evidence.sha256').read_text().splitlines():
 h,f=row.split()
 assert sha(f)==h
for f in ['PLAN','dev_lock']:assert sha(f+'.json')==(p/(f+'.sha256')).read_text().strip()
for f in ['adapter.py','controller.py','candidate.py','freeze.py']:assert sha(f)==read('PLAN.json')['code'][f]
assert read('COMPLETE.json')['result']==sha('candidate_results.json')
r=read('candidate_results.json')['results']
d=read('dev_lock.json')
ap=np.load(p/'paired_ap.npz')
q=np.array(list(itertools.combinations(range(20),5)))
assert q.tolist()==d['inventories']
def choose(x):return np.argmax(x>=x.max(axis=-1,keepdims=True)-1e-10,axis=-1)
def verify(vec,ref,key='point'):
 np.testing.assert_allclose([vec[0],*np.quantile(vec[1:],[.025,.975])],[ref[key],*ref['ci95']],atol=1e-8,rtol=0)
names=read('dev/yw400.ok')['words']
original=root.parent.parent/'candidate_ota/verified'
old=np.load(original/'paired_ap.npz')
report={}; rows=[]; classes=[]
for u in (400,800):
 for split,n in [('dev',586),('test',11738)]:
  info=read(f'{split}/yw{u}.ok')
  other=json.loads((original/f'{split}/ota{u}.ok').read_bytes())
  assert info['input_hashes']==other['input_hashes'] and info['gt']==other['gt']
  assert info['words']==names==other['words'] and len(info['covered'])==n
  assert [a[:2] for a in info['covered']]==[b[:2] for b in other['covered']]
  assert len(set(a[0] for a in info['covered']))==n and all(0<=a[2]<=300 for a in info['covered'])
  assert info['plan']==sha('PLAN.json') and info['weights']=='b3e3dc3fdc654b72dd35dcb4743fe4670718f510798729a057fa457fda4a83f6'
  assert info['tokens']==read('dev/yw400.ok')['tokens']
  score=read(f'{split}/yw{u}.score.json')
  assert score['n']==n and score['prediction']==info['sha']
  assert (split=='dev' and info['at']<d['at']) or (split=='test' and info['at']>d['at'])
  x=ap[f'{split}{u}']
  np.testing.assert_allclose(score['ap'],x[0,:,2],atol=1e-8,rtol=0)
  np.testing.assert_allclose(x[:,:,[0,1,5,3,4]],old[f'{split}{u}'],rtol=0,atol=1e-10)
 dev=ap[f'dev{u}'][0];test=ap[f'test{u}']
 assert test.shape==(2001,20,6)
 for i,name in enumerate(names):classes.append([u,name,dev[i,2],test[0,i,2],test[0,i,5],test[0,i,2]-test[0,i,5]])
 for idx,m in [(0,'lft'),(5,'yolo')]:
  verify((test[:,:,2]-test[:,:,idx]).mean(1),r[f'yw_minus_{m}_{u}'])
 report[str(u)]={'L':test[0,:,2].mean(),'S':test[0,:,5].mean(),'devL':dev[:,2].mean(),'gap':r[f'yw_minus_yolo_{u}']}
 for j in [3,4,5]:
  key=f'{j}_{u}';ref=r[key]
  sel=choose(dev[q].mean(1)[:,:j]);base=int(choose(ap['dev800'][0,:,:j].mean(0)))
  assert sel.tolist()==d['decisions'][key]['chosen'] and base==d['decisions'][key]['default']
  ids=[0,1,5,3,4][:j]
  before=choose(dev[q].mean(1)[:,ids]); oldbase=int(choose(ap['dev800'][0][:,ids].mean(0)))
  held=test[0][q].mean(1)
  winner=choose(held[:,:j])
  assert np.bincount(winner,minlength=j).tolist()==r[f'test_best_{u}'][str(j)]
  def policy(s):
   counts=np.zeros((20,6))
   np.add.at(counts,(q.ravel(),np.repeat(s,5)),1.)
   return np.sum(test*counts,axis=(1,2))/q.size
  value=policy(sel); gain=value-test[:,:,base].mean(1)
  verify(gain,ref,'gain')
  diff=value-policy(np.array(ids)[before])
  changes=int((np.array(ids)[before]!=sel).sum())
  report[key]=dict(dev_selected_L=int((sel==2).sum()),test_best_L=int((winner==2).sum()),changed=changes,policy_AP=value[0],delta_vs_S_policy=diff[0],gain=gain[0],ci=ref['ci95'],old_default=ids[oldbase],new_default=base)
  for i,a in enumerate(q):
   rows.append([u,j,'|'.join(names[t] for t in a),ids[before[i]],sel[i],winner[i],held[i,sel[i]]-held[i,ids[before[i]]]])
for f,head,data in [('class_ap.csv','px,class,dev_L,test_L,test_S,L_minus_S',classes),('decisions.csv','px,pool,classes,old_choice,new_choice,test_best,delta',rows)]:
 with (root/f).open('w',newline='',encoding='utf-8-sig') as out:
  w=csv.writer(out);w.writerow(head.split(','));w.writerows(data)
report['id_map']=['L-ft','L-zs','World-v2.1-L','ITC','OTA','World-S']
report['checked']=len(rows)
(root/'summary.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,ensure_ascii=False))
