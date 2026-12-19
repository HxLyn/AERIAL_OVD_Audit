from pathlib import Path
import sys, subprocess,tarfile,io
base='/opt/aerial-audit/LAE-DINO-clean/_p1b_20261217'
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=25','research@YOUR_SERVER']
if sys.argv[1]=='push':
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as t:
        for f in sys.argv[2:]:
            assert Path(f).is_file() and Path(f).name==f
            t.add(f,arcname=f)
    subprocess.run(ssh+[f'mkdir -p {base} && cd {base} && tar --keep-old-files -xf -'],input=buf.getvalue(),check=True)
else:
    text=sys.stdin.read() if sys.argv[1]=='stdin' else ' '.join(sys.argv[1:])
    p=subprocess.run(ssh+[f'cd {base} && export PATH=/opt/conda/envs/lae_torch2/bin:$PATH PYTHONUTF8=1 && bash -s'],input=(text.replace('\r','')+'\n').encode())
    sys.exit(p.returncode)


