import os,time,subprocess,json,sys,traceback
from pathlib import Path
A=Path(__file__).resolve().parent;R=A.parent;os.chdir(R/'mmdetection_lae');g=int(sys.argv[1]);os.environ.update(CUDA_VISIBLE_DEVICES=str(g),PYTHONPATH='.:'+str(A),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
py='/opt/conda/envs/lae/bin/python'
for tag in (A/'early.txt').read_text().splitlines():
 if (A/'raw'/(tag+'.pkl')).exists():continue
 if tag.startswith('vis') and not (A/'vis.ready').exists():continue
 if tag.startswith(('lft','zs')) and not (A/'canvas.ready').exists():continue
 status=A/'status'/tag
 try:status.touch(exist_ok=False)
 except FileExistsError:continue
 m=json.load(open(A/'cfg'/(tag+'.json')));cmd=[py,'tools/test.py',str(A/'cfg'/(tag+'.py')),m['ckpt'],'--work-dir',str(A/'work'/tag)]
 print(time.strftime('%FT%T'),g,'start',tag,flush=True);status.write_text('running')
 with (A/'logs'/(tag+'.log')).open('w') as out:
  print(' '.join(cmd),file=out,flush=True);rc=subprocess.call(cmd,stdout=out,stderr=subprocess.STDOUT)
 if not rc:
  with (A/'status'/(tag+'.sha')).open('w') as out:rc=subprocess.call(['sha256sum',str(A/'raw'/(tag+'.pkl')),cmd[2],m['ann']],stdout=out)
 status.write_text(str(rc)); print(time.strftime('%FT%T'),g,tag,rc,flush=True)
 if rc:time.sleep(20)
