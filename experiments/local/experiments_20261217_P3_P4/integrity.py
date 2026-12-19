from pathlib import Path
import hashlib,json,sys
root=Path('../_r6_20261213')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
local=Path('../review/R9_TWO_SEEDS_20261217/evidence'); old=Path('../R9_preview_20261215_seed1/evidence')
if sys.argv[1]=='record':
    # Mirror no predictions: only the digests leave the remote project.
    sources={str(k.relative_to(root)):sha(k) for k in [root/'val.json',root/'new/design.json',root/'new/strata.csv',root/'geometry.py',root/'stratify.py',root/'score.py']}
    for f in sorted((root/'stats').glob('d[01]s[12]_*.json')):
        m=json.loads(f.read_bytes());tag=f.stem
        for k in [f,f.with_suffix('.npz'),root/f'new/{tag}.npz',root/f'raw/{tag}.pkl']:
            sources[str(k.relative_to(root))]=sha(k)
        assert sources['val.json']==m['gtsha'] and sources[f'raw/{tag}.pkl']==m['sha']
    items=[Path(f) for f in ('rematch.py','rematch.sh','bootstrap.py','weighted.cpp','PLAN.md','after.sh','gt.npz')]
    for d,n in [('p3',12),('area',8),('p4',8)]:
        paths=sorted(Path(d).glob('*.npz'));assert len(paths)==n;items.extend(paths)
    Path('digests.json').write_text(json.dumps(dict(inputs=sources,artifacts={str(f):sha(f) for f in items}),indent=2))
else:
    dig=json.loads(Path('results/digests.json').read_bytes());n=0
    for k,h in dig['inputs'].items():
        p=local/k
        if k.startswith('stats/') or k.startswith('new/'):
            if not p.is_file():p=old/k
            assert sha(p)==h,k;n+=1
        if k.startswith('raw/'):
            m=json.loads((local/'stats'/(Path(k).stem+'.json')).read_bytes());assert m['sha']==h and m['gtsha']==dig['inputs']['val.json'];n+=1
    assert n==50
    for k,h in dig['artifacts'].items():
        assert sha((Path('results') if k.endswith('.npz') else Path('.'))/k)==h,k
    print('PASS: 50 input hashes incl. all 12 raw prediction hashes plus GT vs registry; artifacts',len(dig['artifacts']))
