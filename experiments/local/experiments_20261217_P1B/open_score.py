from itc import *
import importlib,types
# Match using P1's JSON input branch; isolate all outputs under P1B.
def score(split,u):
 assert split in ('dev','test') and u in scales
 manifest=sealed('dev/lock.json')['files'];files=manifest if split=='dev' else sealed('test/final.json')['files']
 for f in ('match.py','core.py','ap.so','design.json'):assert sha(old/f)==manifest[f]
 assert sha(old/split/'draws.npy')==files[f'{split}/draws.npy']
 assert sha(old/'test/final.json')=='6787f1ffd1e0816562e859e62bfad253fbc15e3a432717b267bf35322ccef48f'
 # use the original match module with tag routing only; no change to AP or matching
 source=(old/'match.py').read_text().replace("k=='yolo'","k=='openrsd'").replace("k!='yolo'","k!='openrsd'")
 assert source.count("k=='openrsd'")==1 and source.count("k!='openrsd'")==2
 sys.path.insert(0,str(old));m=types.ModuleType('p1_match');exec(compile(source,str(old/'match.py'),'exec'),m.__dict__)
 m.raw=lambda s,k,a:root/s/f'{k}{a}.json'
 m.canvas=lambda s,a:root.parent/'_r5_20261213'/f'canvas/{a}_800' if s=='dev' else old/f'canvas/{a}'
 W=np.load(old/split/'draws.npy');assert W.shape==((2001,586) if split=='dev' else (4003,11738))
 m.score(split,'openrsd',u,W)
if __name__=='__main__':
 for u in map(int,sys.argv[2:]):score(sys.argv[1],u)
