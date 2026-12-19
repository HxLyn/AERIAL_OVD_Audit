from pathlib import Path as P
from collections import Counter,defaultdict
import csv,json,hashlib,os
os.chdir(P(__file__).resolve().parent)
R=P('results')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return json.loads((R/f).read_bytes())
assert sha(R/'amend11.json')=='9eb13beaeab670b77957ad1fb844afae2ac3a9b0b6b1bdf80369ec2ee3152d5a'
for f,h in read('amend11.json')['files'].items():assert sha(R/f if (R/f).is_file() else P(f))==h,f
a,b=read('trainval.pixels.json'),read('test.pixels.json');assert len(a)==11725 and len(b)==11738
rows=list(csv.DictReader((R/'groups11.csv').open()));d={x[0]:x for x in a+b};assert len(d)==23463 and [r['stem'] for r in rows]==[x[0] for x in b] and all(x[-1] for x in a+b)
assert len([x for x in b if (x[1],x[2])!=(800,800)])==19
for ix in (3,4):
    v={x[ix] for x in a};cnt=Counter(x[ix] for x in b);assert sum(x[ix] in v for x in b)==23 and Counter(cnt.values())=={1:11720,2:9}
    clean=[d[r['stem']][ix] for r in rows if int(r['screened'])];assert len(clean)==len(set(clean))==11687 and not v.intersection(clean)
block=defaultdict(list);dev={P(x[1]).stem for x in read('dev/images.json')}
for r in rows:
    x=r['stem'];p=r['peer'];block[r['group']].append(x)
    if not p:assert int(r['screened']);continue
    assert p not in dev and not int(r['screened'])
    if r['relation'].endswith('exact'):assert d[x][3:5]==d[p][3:5]
    else:assert d[x][4]!=d[p][4] and (int(d[x][5],16)^int(d[p][5],16)).bit_count()<=5
assert len(block)==11725 and sorted(v for v in block.values() if len(v)==2)==sorted(x[:2] for x in read('within.json'))
summary=dict(groups=len(block),counts=Counter(r['relation'] for r in rows),official=len(rows),screened=len(clean),verified_hashes=len(read('amend11.json')['files']));print(summary);(R/'independent_groups.json').write_text(json.dumps(summary,indent=2))
