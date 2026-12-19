from score import *
import time
jobs=[f'd{d}s{s}_{z}' for d in range(2) for s in (1,2) for z in (640,800,1280)]+(A/'queue.txt').read_text().splitlines()
with concurrent.futures.ProcessPoolExecutor(5) as pool:
 for _ in range(1440):
  for tag in jobs[:]:
   p=A/'status'/tag
   if (A/'stats'/(tag+'.json')).exists():jobs.remove(tag);continue
   if not p.exists() or p.read_text().strip()!='0':continue
   ann=T if tag.startswith('d') else Path(json.load(open(A/'cfg'/(tag+'.json')))['ann']);pool.submit(safe,(tag,A/'raw'/(tag+'.pkl'),ann,None));jobs.remove(tag)
  if not jobs:break
  time.sleep(5)
