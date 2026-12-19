#!/usr/bin/env python3
"""Copy archived experiment sources to a new workspace and replace normalized paths."""
from pathlib import Path
import argparse, json, shutil

ROOT = Path(__file__).resolve().parents[1]
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--conda-root",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True,
                   help="Original LAE-DINO project layout containing data/LAE-FOD and data/VisDrone")
    a = p.parse_args()
    dest = a.workspace.resolve()
    if dest.exists():
        raise SystemExit("Choose a new workspace path. Existing runs are never overwritten.")
    src = ROOT/"experiments/reference_workspace"
    shutil.copytree(src,dest)
    shutil.copytree(ROOT/"third_party/runtime/ota-engine/engine", dest/"_r13_ota_20261218_v1/engine", dirs_exist_ok=True)
    replacements = {
        "/opt/aerial-audit/LAE-DINO-clean": dest.as_posix(),
        "/opt/aerial-audit/LAE-DINO": a.data_root.resolve().as_posix(),
        "/opt/conda": a.conda_root.resolve().as_posix()}
    changed=[]
    for f in dest.rglob("*"):
        if f.is_file() and f.suffix in (".py",".sh",".json",".yaml",".yml",".md",".cpp"):
            s=f.read_text("utf8")
            t=s
            for old,new in replacements.items():t=t.replace(old,new)
            if t!=s:f.write_text(t,"utf8");changed.append(f.relative_to(dest).as_posix())
    (dest/"MATERIALIZATION.json").write_text(json.dumps({
        "source":str(src),"replacements":replacements,"changed":changed,
        "notice":"Historical run seals refer to original bytes. Prepare new plans and seals for new raw runs. This tool does not run models or weaken the archived checks."
    },indent=2)+"\n","utf8")
    print(dest)

if __name__ == "__main__":main()
