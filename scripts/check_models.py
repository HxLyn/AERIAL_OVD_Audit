#!/usr/bin/env python3
"""Verify selected downloaded files against the retained experiment hashes."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--models",nargs="+",help="Catalog IDs. Default checks primary/expanded detector weights.")
    a=p.parse_args()
    rows=json.loads((ROOT/"metadata/MODELS.json").read_text("utf8"))["models"]
    ids=a.models or ["zs","lft","worlds","itc","ota"]
    byid={x["id"]:x for x in rows}
    if set(ids)-set(byid):p.error("Unknown model ID")
    failed=False
    for key in ids:
        row=byid[key]
        if row["artifact_kind"]!="external_weight":
            print("SKIP_NON_FILE",key,row["download_url"])
            continue
        f=a.root/row["filename"]
        if not f.is_file():
            print("MISSING",key,f)
            failed=True
            continue
        h=hashlib.sha256()
        with f.open("rb") as stream:
            for block in iter(lambda:stream.read(4194304),b""):h.update(block)
        actual=h.hexdigest();expected=row.get("experiment_sha256")
        state="UNRECORDED_HASH" if expected is None else ("MATCH" if actual==expected else "HASH_MISMATCH")
        print(state,key,actual)
        failed |= expected is not None and actual!=expected
        if row["notes"]:print("  "+row["notes"])
    raise SystemExit(int(failed))
if __name__=="__main__":main()
