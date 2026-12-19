import os,time,subprocess,json,sys,traceback
from pathlib import Path
A=Path(__file__).resolve().parent;R=A.parent;os.chdir(R/'mmdetection_lae');g=int(sys.argv[1]);os.environ.update(CUDA_VISIBLE_DEVICES=str(g),PYTHONPATH='.:'+str(A),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
py='/opt/conda/envs/lae/bin/python'
last=f'd{g%2}s1_{1280 if g<2 else 800}'
while True:
 p=A/'logs'/(last+'.log');pid=int((A/f'g{g}.pid').read_text())
 if not Path('/proc/'+str(pid)).exists() or (p.exists() and 'Evaluating bbox...' in p.read_text(errors='replace')):break
 time.sleep(5)
for tag in (A/'queue.txt').read_text().splitlines():
 if (A/'raw'/(tag+'.pkl')).exists():continue
 if tag.startswith('vis') and not (A/'vis.ready').exists():continue
 if tag.startswith(('lft','zs')) and not (A/'canvas.ready').exists():continue
 status=A/'status'/tag
 try:status.touch(exist_ok=False)
 except FileExistsError:continue
 import ast
 source=(A/'cfg'/(tag+'.py')).read_text();keys=set('custom_imports default_hooks default_scope env_cfg load_from log_level log_processor model randomness resume test_cfg test_dataloader test_evaluator visualizer work_dir'.split())
 tree=ast.parse(source);lines=source.splitlines(True);parts=[lines[node.lineno-1:node.end_lineno] for node in tree.body if isinstance(node,ast.Assign) and node.targets[0].id in keys]
 mini=A/'cfg'/(tag+'_test.py');mini.write_text(''.join(''.join(lines1) for lines1 in parts));assert len(parts)==len(keys)
 m=json.load(open(A/'cfg'/(tag+'.json')));cmd=[py,'tools/test.py',str(mini),m['ckpt'],'--work-dir',str(A/'work'/tag)]
 print(time.strftime('%FT%T'),g,'start',tag,flush=True);status.write_text('running')
 with (A/'logs'/(tag+'.log')).open('w') as out:
  print(' '.join(cmd),file=out,flush=True);rc=subprocess.call(cmd,stdout=out,stderr=subprocess.STDOUT)
 if not rc:
  with (A/'status'/(tag+'.sha')).open('w') as out:rc=subprocess.call(['sha256sum',str(A/'raw'/(tag+'.pkl')),cmd[2],m['ann']],stdout=out)
 status.write_text(str(rc)); print(time.strftime('%FT%T'),g,tag,rc,flush=True)
 if rc:time.sleep(20)
