from candidate import *
import tarfile
verify()
assert sha(A/'candidate_results.json')==read(A/'COMPLETE.json')['result']
assert sha(A/'dev_lock.json')==(A/'dev_lock.sha256').read_text().strip()
d=read(A/'dev_lock.json')
for path,h in d['files'].items():assert sha(path)==h
prev=read(C/'_r13_yoloe_eval_20261218_v1/dev_lock.json')
report=read(A/'candidate_results.json')['results']
brief={}
ap={}
for u in SIDES:
 for split,n in [('dev',586),('test',11738)]:
  p=dest(split,u)
  info=read(p.with_suffix('.ok'))
  sc=read(p.with_suffix('.score.json'))
  prior=read(C/f'_r13_yoloe_eval_20261218_v1/{split}/yoloe{u}.ok')
  assert info['input_hashes']==prior['input_hashes']
  assert sc['prediction']==info['sha']==sha(info['prediction'])
  assert sc['npz']==sha(apfile(split,'ota',u))
  assert sc['n']==n and sc['draws']==(0 if split=='dev' else 2000)
  assert sc['gt']==info['gt']==prior['gt']
  assert info['words']==prior['words']
  assert len(info['covered'])==len(set(v[0] for v in info['covered']))==n
  assert all(v[2]==300 for v in info['covered'])
  assert sc['weights']==read(C/f'_r13_yoloe_eval_20261218_v1/{split}/yoloe{u}.score.json')['weights']
  ap[f'{split}{u}']=arrays(split,u)
  np.testing.assert_allclose(ap[f'{split}{u}'][0,:,4],sc['ap'],atol=1e-8,rtol=0)
 assert d['decisions'][f'4_{u}']==prev['decisions'][f'4_{u}']
 for count in (4,5):
  k=f'{count}_{u}';r=report[k];v=r['dev'];assert v==d['decisions'][k]
  assert r['switches']==15504-v['selected'][v['default']]
  brief[k]={a:b for a,b in r.items() if a!='dev'}
  brief[k].update({a:b for a,b in v.items() if a not in ('chosen','default')})
 for k in [f'ota_minus_lft_{u}',f'diagnostic_{u}']:brief[k]=report[k]
np.savez_compressed('paired_ap.npz',**ap)
save(A/'summary.json',dict(checked=now(),result=sha(A/'candidate_results.json'),paired_ap=sha(A/'paired_ap.npz'),data=brief))
print(json.dumps(brief,indent=1))
with tarfile.open('results.tgz','w:gz') as tar:
 for p in ['summary.json','paired_ap.npz','controller.log','candidate_results.json','COMPLETE.json','audit.py','logs','test/ota400.score.json','test/ota800.score.json','test/ota400.ok','test/ota800.ok']:
  tar.add(p)
print(sha('results.tgz'))
