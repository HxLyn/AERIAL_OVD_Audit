from pathlib import Path
import ast,csv,gzip,json,re
ROOT=Path(__file__).resolve().parents[1]

def test_no_weights_or_images():
    bad={".pth",".pt",".ckpt",".safetensors",".onnx",".engine",".pkl",".pickle",".bin",".ts",".jpg",".jpeg",".tif",".tiff",".png"}
    assert not [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and p.suffix.lower() in bad and p.relative_to(ROOT).as_posix() != "releases/selection_audit_R13_20261218/results/margin_sensitivity.png"]

def test_model_catalog():
    d=json.loads((ROOT/"metadata/MODELS.json").read_text("utf8"))
    assert not d["weights_included"]
    assert len({x["id"] for x in d["models"]})==len(d["models"])
    assert all(not x["download_url"] or x["download_url"].startswith("https://") for x in d["models"])
    assert all(not x["experiment_sha256"] or re.fullmatch("[a-f0-9]{64}",x["experiment_sha256"]) for x in d["models"])

def test_runtime_sources_parse():
    for root in ("scripts","code","experiments","third_party"):
        for p in (ROOT/root).rglob("*.py"):
            ast.parse(p.read_text("utf-8-sig"),filename=str(p))

def test_compressed_logs():
    rows=list(csv.DictReader((ROOT/"logs/INDEX.csv").open(encoding="utf8")))
    assert len(rows)>0
    for row in rows:
        p=ROOT/row["file"]
        s=gzip.decompress(p.read_bytes()).decode("utf8")
        assert not re.search(r"(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2,3}",s)
        assert not re.search(r"/home/[^/\s]+/",s)
