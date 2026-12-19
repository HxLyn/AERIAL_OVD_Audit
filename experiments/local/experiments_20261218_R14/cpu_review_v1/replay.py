"""Reproduce into a fresh timestamped directory without changing retained evidence."""
from pathlib import Path
from datetime import datetime
import importlib.util, os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
A=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cpu_review_analysis',A/'analyze.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
new=A/('replay_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
new.mkdir(exist_ok=False)
m.A=new
m.INPUT=A/'inputs'
m.OUT=new/'output'
m.main()
print('Fresh reproduction saved to',new)
