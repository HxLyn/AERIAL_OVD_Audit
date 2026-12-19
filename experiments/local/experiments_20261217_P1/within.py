import numpy as np,json,hashlib,csv,itertools
from pathlib import Path as P
r=P('results');a,b=[json.loads((r/(p+'.pixels.json')).read_bytes()) for p in ('trainval','test')];j=json.loads((r/'overlap.json').read_bytes());m={x[0]:x for x in a+b};assert len(m)==23463 and all(x[-1] for x in a+b)
look=np.array([bin(x).count('1') for x in range(256)],dtype='uint8');v=np.array([int(i[5],16) for i in b],dtype='uint64');within=[]
for i,w in enumerate(v):
    d=look[(v[:i]^w).view('uint8').reshape(-1,8)].sum(1);within.extend([[b[k][0],b[i][0],int(d[k])] for k in np.flatnonzero(d<=5)])
print('test within near',within);print('extra', [x for x in within if x[:2] not in j['contains_test']]);(r/'within.json').write_text(json.dumps(within))
