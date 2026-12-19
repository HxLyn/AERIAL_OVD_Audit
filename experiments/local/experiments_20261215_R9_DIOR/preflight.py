"""Offline preflight. No test AP, no network, no writes to R6."""
import csv, hashlib, itertools, json, math, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
P=Path(__file__).resolve().parent
E=P.parent/'R9_preview_20261215_seed1/evidence'
D=json.loads((P/'design.json').read_bytes()); I=json.loads((P/'inventory.json').read_bytes())
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok: raise ValueError(msg)
need(I['unique_ids']==D['test_expected'] and I['image_list_matches'] and I['ids_sha256']==D['test_ids_sha256'],'IDs')
C={c['id']:c['name'] for c in I['categories']};need(sorted(C)==list(range(1,21)),'categories')
need(len(D['tasks'])==len({t[0] for t in D['tasks']})==8,'tasks')
for k,name,q in D['tasks']:need(0<len(q)==len(set(q)) and set(q)<=C.keys(),k)
reg=read(E/'dior_registry.csv'); scores=read(E/'dior_ap.csv'); n=0;ap={}
for s in D['content']:
    gts=set()
    for short,m in [('zs','ZS'),('lft','L-ft')]:
        tag=f'{short}{s}_800'; r,=[x for x in reg if x['tag']==tag]
        need(r['role']=='geometry' and r['checkpoint_sha256']==D['weights_sha256'][m],tag)
        need(int(r['images'])==D['dev_images'] and int(r['gt'])==3379 and list(map(int,r['queried_ids'].split('|')))==list(range(1,21)),tag)
        gts.add(r['gt_sha256']);items=[x for x in scores if x['tag']==tag]; n+=1
        need(len(items)==20 and {int(x['id']):x['name'] for x in items}==C,tag+' class order')
        ap[m,s]={int(x['id']):float(x['AP100']) for x in items}
        need(all(0<=v<=100 for v in ap[m,s].values()),tag+' AP range')
    need(len(gts)==1,'paired GT')
gaps={s:[sum(ap['ZS',s][j]-ap['L-ft',s][j] for j in q)/5 for q in itertools.combinations(sorted(C),5)] for s in (800,400)}
need([sum(x>1e-10 for x in gaps[s]) for s in (800,400)]==[1,3479],'legacy direction')
mean=sum(max(0,x) for x in gaps[400])/len(gaps[400]);need(abs(mean-.2722294233445784)<1e-7,'legacy metric')
need(not I['part_mismatch_offsets'] and I['part_overlap_bytes']==I['part_bytes'],'part prefix')
rows=[]; size=I['block_size']; total=I['target_bytes']
for i in range(0,total,size):
    ok=str(i) in I['local_block_hashes_unverified'];bad=str(i) in I['bad_size_offsets'];missing=i in I['missing_offsets']
    need(sum([ok,bad,missing])==1,'chunk state')
    if not ok:rows.append((i,min(total,i+size)-1,min(total-i,size),'incomplete' if bad else 'missing'))
need(sum(x[2] for x in rows)==I['bytes_needed'],'range sum')
ref=[E/'dior_ap.csv',E/'dior_registry.csv',P.parent/'review/P1_ARCH_AUDIT_20261215/02_inventory.txt',P.parent/'experiments_20261213_R6/get_dior_retry.py']
need(D['weights_sha256']['YOLOv8s-Worldv2'] in ref[2].read_text(encoding='utf-8-sig'),'YOLO reference')
need(D['test_zip_sha256_from_R6'] in ref[3].read_text(),'R6 hash')
if sys.argv[1:]==['--seal']:
    with (P/'ranges.csv').open('x',encoding='ascii',newline='') as f:
        w=csv.writer(f);w.writerow(['start','end_inclusive','bytes','reason']);w.writerows(rows)
    with (P/'tasks.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['task','description','categories']);w.writerows((k,name,'|'.join(C[i] for i in q)) for k,name,q in D['tasks'])
    files=[P/s for s in ('PROTOCOL.md','design.json','inventory.py','inventory.json','preflight.py','ranges.csv','tasks.csv')]+ref
    obj={'sealed_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),'status':'analysis design only; test not released','sha256_under_submission':{p.relative_to(P.parent).as_posix():digest(p) for p in files}}
    with (P/'seal.json').open('x',encoding='ascii') as f:json.dump(obj,f,indent=2)
seal=json.loads((P/'seal.json').read_bytes())
for k,v in seal['sha256_under_submission'].items():need(digest(P.parent/k)==v,k)
print('PASS',len(seal['sha256_under_submission']),'files; tasks',len(D['tasks']),'dev registry entries',n,'legacy dev same-set oracle',mean,'ranges',len(rows),'bytes',I['bytes_needed'],'test NOT released')
print('seal sha256',digest(P/'seal.json'))
