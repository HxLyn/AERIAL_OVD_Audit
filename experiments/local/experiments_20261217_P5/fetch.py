from pathlib import Path
import tarfile,io,subprocess,sys,hashlib,json
base='/opt/aerial-audit/LAE-DINO-clean/'
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','research@YOUR_SERVER']
def fetch(job,out,paths):
    cmd='cd '+base+job+' && test -s finished.json && tar cf - '+paths
    raw=subprocess.check_output(ssh+[cmd]);out=Path(out)
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for t in tar:
            target=out/t.name
            assert target.resolve().is_relative_to(out.resolve())
            if t.isdir():continue
            assert t.isfile()
            target.parent.mkdir(parents=True,exist_ok=True);data=tar.extractfile(t).read()
            if target.exists():assert target.read_bytes()==data,target
            else:
                with target.open('xb') as f:f.write(data)
    print(job,len(raw))
if __name__=='__main__':
    if sys.argv[1]=='p5':fetch('_p5_20261217','.','finished.json study.log pilot.log design.sha256 evidence')
    else:
        for tag in ('a','b'):
            fetch('_p2'+tag+'_20261217','evidence/'+tag,'finished.json inputs.json scripts3.sha256 stats 640/fit2/args.yaml 960/fit2/args.yaml 640/fit2/results.csv 960/fit2/results.csv 640/trained.json 960/trained.json 640/steps.jsonl 960/steps.jsonl 640/status3 960/status3 logs/pipeline3 '+(('failed-font/logs/run640 failed-font/logs/run960 logs2/preflight' if tag=='b' else '')))

