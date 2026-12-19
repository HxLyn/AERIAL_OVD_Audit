from pathlib import Path
import subprocess,sys,json
ROOT=Path(__file__).resolve().parents[1]
def test_materialize_new_workspace(tmp_path):
    dest=tmp_path/"new-workspace"
    command=[sys.executable,str(ROOT/"scripts/materialize_workspace.py"),
        "--workspace",str(dest),"--conda-root",str(tmp_path/"conda"),
        "--data-root",str(tmp_path/"data")]
    subprocess.run(command,check=True,capture_output=True)
    assert (dest/"_r13_ota_20261218_v1/engine/core/workspace.py").is_file()
    assert str((tmp_path/"conda").as_posix()) in (dest/"_r14_cross_20261218_v1/base.py").read_text("utf8")
    assert (dest/"MATERIALIZATION.json").is_file()
    assert subprocess.run(command,capture_output=True).returncode!=0
