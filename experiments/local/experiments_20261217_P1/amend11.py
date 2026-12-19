from core import *
from prepare import L

def build():
    assert sha('dev/lock.json')==L and not list(P('test').iterdir()) and not P('canvas').exists()
    train=read('trainval.pixels.json');test=read('test.pixels.json');ids0=[x[0] for x in test];assert len(set(ids0))==11738 and ids0==(S/'meta/test.txt').read_text().split() and all(x[-1] for x in test+train)
    a=read('overlap.json');pairs=read('within.json');types={p[0]:[p[1],'inside_exact' if p[:2] in a['contains_test'] else 'inside_near'] for p in pairs};assert len(types)==13
    cross={v:[u,'cross_exact' if [u,v] in a['contains_test'] else 'cross_near'] for u,v,d in a['near']};assert len(cross)==25
    assert {tuple(v) for v in a['contains_test']}=={tuple(v[:2]) for v in a['near']+pairs if v[2]==0 and v[:2] in a['contains_test']}
    verified={('02341','15773'),('01213','18879'),('14010','18547'),('20179','21246'),('15454','21647'),('21941','22234')};assert {tuple(v[:2]) for v in a['near']+pairs if v[:2] not in a['contains_test']}==verified
    ft,lae,dev=[{P(x['file_name']).stem for x in read(I/(s+'.json'))['images']} for s in ['DIOR_train','processed_LAE-1M_DIOR_train','DIOR_val']];assert all(p[0] in ft-dev for p in cross.values());assert not (set(ids0)&(ft|lae|dev))
    group={};flag={**cross,**types};parent={}
    for u,(v,reason) in types.items():flag[v]=[u,reason];parent[v]=u
    assert len(flag)==51;rows=[]
    for i,k in enumerate(ids0):
        g=group.setdefault(parent.get(k,k),len(group));peer,reason=flag.get(k,['','singleton']);rows.append([i,k,g,peer,reason,int(k not in flag),int(peer in ft),int(peer in lae)])
    assert len(group)==11725 and sum(r[5] for r in rows)==11687
    with open('groups11.csv','x') as f:
        w=csv.writer(f);w.writerow(['id','stem','group','peer','relation','screened','peer_ft','peer_lae']);w.writerows(rows)
    sources=['groups11.csv','AMENDMENT11.md','dev/lock.json','archive.ok','audit.py','within.json','within.jpg','pair_02341.jpg','pair_01213.jpg','overlap.json','pairs.csv','trainval.pixels.json','test.pixels.json','xml.json','logs/pipeline','amend11.py','prepare11.py','execute11.py','match11.py','evaluate11.py','pipeline11.sh','prepare.py','evaluate.py','match.py']
    seal('amend11.json',dict(files={p:sha(p) for p in sources},test_ap_seen=False,inference_started=False,full=11738,groups=len(group),screened=11687,dev_lock=L,exposure='local lists only',cross_ft=len(cross),cross_lae=sum(p[0] in lae for p in cross.values())))
def verified():
    for f,h in check('amend11.json')['files'].items():assert sha(f)==h,f
if __name__=='__main__':build();verified()
