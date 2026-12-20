from pathlib import Path
import subprocess, sys, shutil
ROOT=Path(__file__).resolve().parents[1]
def test_r28_checks(tmp_path):
    work=tmp_path/'r28'
    shutil.copytree(ROOT/'protocol/r28',work)
    for name in ['verify_checksums','verify_assignment','verify_holdout','verify_matched']:
        subprocess.run([sys.executable,str(work/'tools'/f'{name}.py')],check=True)
