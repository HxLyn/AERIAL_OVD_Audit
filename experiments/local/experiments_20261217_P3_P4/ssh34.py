import sys,subprocess,tarfile,io,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
base='/opt/aerial-audit/LAE-DINO-clean/_p34_20261217'
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','research@YOUR_SERVER']
if sys.argv[1]=='push':
    b=io.BytesIO()
    with tarfile.open(fileobj=b,mode='w') as t:
        for x in sys.argv[2:]:
            p=Path(x);assert p.is_file();t.add(p,arcname=p.name)
    subprocess.run(ssh+[f'mkdir -p {base} && cd {base} && tar --keep-old-files -xf -'],input=b.getvalue(),check=True)
elif sys.argv[1]=='pull':
    b=subprocess.check_output(ssh+[f'cd {base} && tar cf - '+ ' '.join(sys.argv[2:])]); root=Path('results').resolve()
    with tarfile.open(fileobj=io.BytesIO(b)) as t:
        for m in t:
            p=(root/m.name).resolve();assert m.isfile() and root in p.parents;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(t.extractfile(m).read())
else:
    cmd=' '.join(sys.argv[1:]) if sys.argv[1]!='stdin' else sys.stdin.read()
    sys.exit(subprocess.run(ssh+[f'cd {base} && export PATH=/opt/conda/envs/lae_torch2/bin:$PATH PYTHONUTF8=1 && bash -s'],input=(cmd.replace('\r','')+'\n').encode()).returncode)

