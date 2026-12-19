#!/usr/bin/env python3
"""CPU reconstruction of the original DIOR result, candidate pools and crossed controls."""
from pathlib import Path
import argparse, csv, gzip, itertools, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-10
INVENTORIES = np.asarray(list(itertools.combinations(range(20), 5)))
Q = np.zeros((len(INVENTORIES), 20))
Q[np.arange(len(INVENTORIES))[:, None], INVENTORIES] = .2

def pick(x):
    return np.argmax(x >= x.max(axis=-1, keepdims=True) - EPS, axis=-1)

def estimate(x):
    return dict(point=float(x[0]), ci95=np.quantile(x[1:], [.025, .975]).tolist())

def assert_estimate(x, archived):
    np.testing.assert_allclose([x[0], *np.quantile(x[1:], [.025, .975])],
        [archived["point"], *archived["ci95"]], atol=1e-9, rtol=0)

def write_csv(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def candidate_pools(out):
    z = np.load(ROOT / "artifacts/current/paired_ap.npz", allow_pickle=False)
    models = ["lft", "zs", "yolo", "itc", "ota"]
    pools = [["lft","zs","yolo"], ["lft","zs","itc"],
             ["lft","zs","itc","ota"], ["zs","itc"], ["zs","itc","ota"]]
    summaries, decisions = [], []
    for pool in pools:
        ids = [models.index(m) for m in pool]
        for side in (400, 800):
            d = np.take(z[f"dev{side}"][0], ids, axis=-1)
            t = np.take(z[f"test{side}"], ids, axis=-1)
            d800 = np.take(z["dev800"][0], ids, axis=-1)
            dev = Q @ d
            chosen = pick(dev)
            point = Q @ t[0]
            defaults = {"dev800": int(pick(d800.mean(0))), "actual_size": int(pick(d.mean(0)))}
            for baseline, default in defaults.items():
                # Linear category coefficients avoid expanding every bootstrap draw
                # into a 15504-inventory tensor.
                coef = Q.T @ (np.eye(len(pool))[chosen] - np.eye(len(pool))[default]) / len(Q)
                gain = np.einsum("bcm,cm->b", t, coef)
                gains = point[np.arange(len(Q)), chosen] - point[:, default]
                np.testing.assert_allclose(gain[0], gains.mean(), atol=1e-10, rtol=0)
                switched = chosen != default
                s = dict(pool="+".join(pool), side=side, baseline=baseline,
                         default=pool[default], gain=float(gain[0]),
                         ci_low=float(np.quantile(gain[1:], .025)),
                         ci_high=float(np.quantile(gain[1:], .975)),
                         switches=int(switched.sum()),
                         harmful=int((switched & (gains < -EPS)).sum()))
                summaries.append(s)
                if baseline == "dev800":
                    for inv, c, margin, g in zip(INVENTORIES, chosen,
                        dev[np.arange(len(Q)), chosen] - dev[:, default], gains):
                        decisions.append(dict(pool=s["pool"], side=side,
                            category_ids=",".join(str(v+1) for v in inv),
                            default=pool[default], selected=pool[int(c)],
                            dev_margin=float(margin), test_gain=float(g)))
    primary = next(s for s in summaries if s["pool"] == "lft+zs+yolo" and s["side"] == 400 and s["baseline"] == "dev800")
    np.testing.assert_allclose(primary["gain"], -.39727804958729657, atol=1e-9, rtol=0)
    assert primary["switches"] == 3479 and primary["harmful"] == 2919
    write_csv(out/"candidate_pools.csv", summaries)
    write_csv(out/"inventory_decisions.csv.gz", decisions)
    return dict(primary=primary, pool_conditions=len(summaries),
                inventory_decisions=len(decisions), original_inventory_count=len(Q))

def crossed(out):
    root = ROOT/"artifacts/current/cross"
    z = np.load(root/"crossed_ap.npz", allow_pickle=False)
    curves = np.load(root/"curves.npz", allow_pickle=False)
    r = json.loads((root/"RESULTS.json").read_text("utf8"))
    lock = json.loads((root/"dev_lock.json").read_text("utf8"))
    groups = [np.asarray(v)-1 for v in r["groups"].values()]
    assert len(groups) == 12
    assert all(sum(c in g for g in groups) == 3 for c in range(20))
    models = ["lft", "zs", "itc", "ota"]
    result, selected_curves, checks = {}, {}, 0
    for mode in ("padded", "native400", "lowres800"):
        df = z[f"dev_{mode}_fullclass"][0]
        tf = z[f"test_{mode}_fullclass"]
        for query in ("full", "short"):
            d = np.stack([df[g].mean(0) for g in groups]) if query == "full" else z[f"dev_{mode}_shortlists"][0]
            t = np.stack([tf[:,g].mean(1) for g in groups],1) if query == "full" else z[f"test_{mode}_shortlists"]
            cell = f"{mode}_{query}"
            choice = pick(d)
            np.testing.assert_array_equal(choice, lock["decisions"][cell]["chosen"])
            selected = t[:,np.arange(12),choice]
            vals = {"selected": selected}
            defaults = {"global800_default": int(pick(z["dev_reference800"].mean(0))),
                        "geometry_full_default": int(pick(df.mean(0))),
                        "aggregate_default": int(pick(d.mean(0)))}
            for key,j in defaults.items():
                assert j == lock["decisions"][cell][key]
                vals["fixed_"+key] = t[:,:,j]
                vals["gain_vs_"+key] = selected-t[:,:,j]
            for key,v in vals.items():
                np.testing.assert_allclose(v, curves[cell+"__"+key], atol=1e-9, rtol=0)
            result[cell] = {}
            for subset,ix in [("all12",np.arange(12)),("original4",np.arange(4)),("additional8",np.arange(4,12))]:
                result[cell][subset] = {}
                for key,v in vals.items():
                    x = v[:,ix].mean(1)
                    assert_estimate(x,r["cells"][cell]["summaries"][subset][key])
                    result[cell][subset][key] = estimate(x)
                    checks += 1
            selected_curves[cell] = vals
    # Verify prompt, geometry and interaction contrasts against retained summaries.
    for name,archived in r["contrasts"].items():
        if "_prompt_geometry_interaction_" in name:
            mode,key = name.split("_prompt_geometry_interaction_",1)
            x = selected_curves[mode+"_short"][key]-selected_curves[mode+"_full"][key]-selected_curves["padded_short"][key]+selected_curves["padded_full"][key]
        elif "_short_minus_full_" in name:
            mode,key = name.split("_short_minus_full_",1)
            x = selected_curves[mode+"_short"][key]-selected_curves[mode+"_full"][key]
        else:
            mode,rest = name.split("_minus_padded_",1)
            query,key = rest.split("_",1)
            x = selected_curves[mode+"_"+query][key]-selected_curves["padded_"+query][key]
        assert_estimate(x.mean(1),archived)
        checks += 1
    (out/"crossed_results.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    return dict(matched_inventories=12,crossed_conditions=6,verified_summaries_and_contrasts=checks)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"outputs/replay")
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    report = dict(status="PASS",dior=candidate_pools(a.out),crossed=crossed(a.out),
        scope="CPU replay of retained numerical evidence. No training or inference is run.")
    (a.out/"verification.json").write_text(json.dumps(report,indent=2)+"\n","utf8")
    print(json.dumps(report,indent=2))

if __name__ == "__main__":
    main()
