"""Exploratory CPU-only reanalysis of retained R13 AP and ranked matches.

No model loading, inference, package installation, or modification of R14 inputs.
All gains include unchanged inventories. Test data have already been examined.
"""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import itertools
import json
import platform
import sys
import time

import numpy as np

A = Path(__file__).resolve().parent
R13 = A.parents[1] / "experiments_20261218_R13"
INPUT = A / "inputs"
OUT = A / "output"
EPS = 1e-10
MODELS = ["lft", "zs", "yolo", "itc", "ota"]
POOLS = [["lft", "zs"], ["zs", "itc"], ["zs", "itc", "ota"], ["lft", "zs", "itc", "ota"]]
THRESHOLDS = [0, .05, .1, .25, .5, 1, 2, 3, 5]
INV = np.array(list(itertools.combinations(range(20), 5)))
Q = np.zeros((len(INV), 20))
Q[np.arange(len(INV))[:, None], INV] = .2
assert len(Q) == 15504


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def write(p, data):
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def csv_write(p, rows):
    with Path(p).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def win(x):
    return np.argmax(x >= x.max(axis=-1, keepdims=True) - EPS, axis=-1)


def metric(test, choice, default):
    point = Q @ test[0]
    actual = point[np.arange(len(Q)), choice] - point[:, default]
    coef = Q.T @ (np.eye(test.shape[-1])[choice] - np.eye(test.shape[-1])[default]) / len(Q)
    draws = np.einsum("bcm,cm->b", test[1:], coef)
    assert np.isfinite(draws).all() and len(draws) == 2000
    np.testing.assert_allclose(np.sum(test[0] * coef), actual.mean(), atol=1e-10, rtol=0)
    sw = choice != default
    opportunity = (point.max(axis=-1) - point[:, default]).mean()
    regret = (point.max(axis=-1) - point[np.arange(len(Q)), choice]).mean()
    np.testing.assert_allclose(opportunity - regret, actual.mean(), atol=1e-10, rtol=0)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(gain=float(actual.mean()), ci_low=float(lo), ci_high=float(hi),
                switches=int(sw.sum()), harmful=int((sw & (actual < -EPS)).sum()),
                helpful=int((sw & (actual > EPS)).sum()), opportunity=float(opportunity),
                regret=float(regret)), actual


def ranked_ap(row, ngt, weights):
    """COCO 101-point AP from retained score-ordered IoU match bits.

    Positive fractional image weights are interpreted as weighted TP, FP and GT
    counts. Binary weights give subgroup AP. Zero-support categories yield NaN.
    """
    total = float(np.dot(ngt, weights))
    if total == 0:
        return float("nan")
    w = weights[row[0]]
    keep = w > 0
    w, bits = w[keep], row[1, keep]
    if not len(w):
        return 0.
    rank = np.cumsum(w)
    recgrid = np.linspace(0, 1, 101)
    value = 0.
    for t in range(10):
        tp = np.cumsum(w * ((bits & (1 << t)) > 0))
        precision = np.maximum.accumulate((tp / rank)[::-1])[::-1]
        ind = np.searchsorted(tp / total, recgrid, side="left")
        valid = ind < len(precision)
        value += precision[ind[valid]].sum() / 101
    return float(value * 10)


def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=True)
    original_path = R13 / "reproduction_table3/data/table3_inputs.npz"
    candidate_path = R13 / "candidate_ota/verified/paired_ap.npz"
    sources = [original_path, candidate_path, R13 / "candidate_ota/verified/candidate_results.json",
               R13 / "reproduction_table3/data/SOURCE_MANIFEST.json", *sorted(INPUT.glob("*"))]
    plan = dict(at=datetime.now().astimezone().isoformat(), analysis="exploratory computational reanalysis",
                status="planned before this script examines new outcome contrasts",
                pools=POOLS, sides=[400, 800], geometry="original 400-in-800 padded and native 800",
                default_rules=["800px_dev", "actual_size_dev"], tie_order=MODELS, tie_epsilon=EPS,
                margin_thresholds=THRESHOLDS, thresholds_scope="descriptive only, never optimized on test",
                density_bins="tercile cutoffs of original development GT counts, method=higher",
                density_reweight="test image weights proportional to dev/test bin frequency ratio",
                density_intervals="point estimates only, no bootstrap intervals in this CPU pass",
                geometry_scope="per-class AP contrasts, no causal attribution to padding or implementation",
                inputs={str(p.resolve()):sha(p) for p in sources}, script_sha256=sha(__file__),
                software=dict(python=sys.version, numpy=np.__version__, platform=platform.platform()),
                scope_limits=["same previously examined test images", "upstream training exposure unresolved",
                              "overlapping inventories are not independent observations",
                              "test intervals conditional on fixed development choices and checkpoints",
                              "density matching adjusts target-count bins only, no causal or geographic inference"])
    planfile = A / "PLAN.json"
    assert not planfile.exists(), "Use a new output directory/version for a repeated analysis."
    write(planfile, plan)
    z = np.load(candidate_path)
    old = np.load(original_path)
    manifest = read(R13 / "reproduction_table3/data/SOURCE_MANIFEST.json")
    assert sha(original_path) == manifest["export_sha256"]
    checks = []
    for side in (400, 800):
        for i, model in enumerate(MODELS[:4]):
            for split in ("dev", "test"):
                x = z[f"{split}{side}"][:, :, i]
                np.testing.assert_array_equal(x, old[f"{split}_{model}{side}"][:len(x)])
    checks.append("All 16 previously exported per-model arrays equal original AP inputs exactly.")
    names = []
    with (R13 / "candidate_ota/class_ap.csv").open(encoding="utf-8-sig") as f:
        names = [row["class"] for row in csv.DictReader(f) if row["pixels"] == "400"]
    assert len(names) == 20
    allrows, threshold_rows, margin_bins, detailed = [], [], [], []
    archived = read(R13 / "candidate_ota/verified/candidate_results.json")["results"]
    for side in (400, 800):
        for pool in POOLS:
            ids = [MODELS.index(m) for m in pool]
            dev = z[f"dev{side}"][0][:, ids]
            test = z[f"test{side}"][:, :, ids]
            choice = win(Q @ dev)
            devscores = Q @ dev
            defaults = dict(dev800=int(win(z["dev800"][0][:, ids].mean(0))),
                            actual_size_dev=int(win(dev.mean(0))))
            poolname = "+".join(pool)
            for baseline, default in defaults.items():
                summary, gain = metric(test, choice, default)
                allrows.append(dict(pool=poolname, side=side, baseline=baseline, default=pool[default],
                                    **summary, selected=json.dumps(dict(zip(pool, np.bincount(choice, minlength=len(pool)).tolist())))))
            default = defaults["dev800"]
            summary, gain = metric(test, choice, default)
            advantage = devscores[np.arange(len(Q)), choice] - devscores[:, default]
            if pool == ["lft", "zs"] and side == 400:
                assert abs(summary["gain"] + .397) < .0005 and summary["switches"] == 3479
            if pool == ["lft", "zs", "itc", "ota"]:
                ref = archived[f"5_{side}"]
                np.testing.assert_allclose(summary["gain"], ref["gain"], atol=1e-10, rtol=0)
                np.testing.assert_allclose([summary["ci_low"], summary["ci_high"]], ref["ci95"], atol=1e-10, rtol=0)
                assert summary["switches"] == ref["switches"] and summary["harmful"] == ref["harmful"]
            for threshold in THRESHOLDS:
                ch = np.where(advantage > threshold + EPS, choice, default)
                m, _ = metric(test, ch, default)
                threshold_rows.append(dict(pool=poolname, side=side, min_dev_gain=threshold, **m))
            bounds = [(0, .25), (.25, .5), (.5, 1), (1, 2), (2, 5), (5, float("inf"))]
            for lower, upper in bounds:
                mask = (choice != default) & (advantage > lower + EPS) & (advantage <= upper + EPS)
                n = int(mask.sum())
                margin_bins.append(dict(pool=poolname, side=side, lower_exclusive=lower,
                                        upper_inclusive=upper if np.isfinite(upper) else "inf", count=n,
                                        mean_test_gain=float(gain[mask].mean()) if n else "",
                                        harmful_fraction=float((gain[mask] < -EPS).mean()) if n else ""))
            for i, cats in enumerate(INV):
                detailed.append(dict(pool=poolname, side=side, inventory="-".join(map(str,cats+1)),
                                     default=pool[default], chosen=pool[choice[i]],
                                     dev_advantage=float(advantage[i]), test_gain=float(gain[i])))
    checks.append("Original -0.397 AP and both OTA extended-pool contrasts, intervals and counts reproduced.")
    csv_write(OUT / "candidate_pools.csv", allrows)
    csv_write(OUT / "margin_thresholds.csv", threshold_rows)
    csv_write(OUT / "margin_bins.csv", margin_bins)
    csv_write(OUT / "inventory_decisions.csv", detailed)
    print("CANDIDATE POOLS", json.dumps(allrows, ensure_ascii=False), flush=True)

    # Re-select using the previously saved official XML AP, keeping test fixed.
    official_dev = np.stack([np.load(INPUT/f"dev_{m}400_official.score.npz")["ap"][0] for m in ["lft","zs"]], -1)
    original_dev = np.stack([old[f"dev_{m}400"][0] for m in ["lft","zs"]], -1)
    default = int(win(np.stack([old[f"dev_{m}800"][0] for m in ["lft","zs"]], -1).mean(0)))
    off_choice, old_choice = win(Q @ official_dev), win(Q @ original_dev)
    assert int((off_choice != old_choice).sum()) == 235
    off_metric, _ = metric(np.stack([old[f"test_{m}400"] for m in ["lft","zs"]], -1), off_choice, default)
    official = dict(changed_choices=235, default="lft", **off_metric,
                    scope="XML annotations on development images only. Test AP and default fixed.")
    write(OUT / "official_xml_sensitivity.json", official)

    # Category-level geometry diagnostics from retained scoring receipts.
    geom = []
    for m in ["lft", "itc"]:
        padded = old[f"test_{m}400"][0]
        crop = np.array(read(INPUT/f"{m}_native400.score.json")["ap"])
        enlarged = np.array(read(INPUT/f"{m}_lowres800.score.json")["ap"])
        for i, name in enumerate(names):
            geom.append(dict(model=m, category_id=i+1, category=name, padded_ap=float(padded[i]),
                             crop_ap=float(crop[i]), enlarged_ap=float(enlarged[i]),
                             crop_minus_padded=float(crop[i]-padded[i]),
                             enlarged_minus_padded=float(enlarged[i]-padded[i])))
    csv_write(OUT / "geometry_by_class.csv", geom)

    # Density changes are computed by re-accumulating TP/FP, never averaging image AP.
    ranks = {m:np.load(INPUT/f"{m}400.score.npz") for m in ["lft","zs"]}
    ngt = ranks["lft"]["ngt"]
    np.testing.assert_array_equal(ngt, ranks["zs"]["ngt"])
    devngt = np.load(INPUT/"dev_lft400.score.npz")["ngt"]
    dcounts, tcounts = devngt.sum(0), ngt.sum(0)
    assert dcounts.sum() == 3379 and tcounts.sum() == 124440
    cuts = np.unique(np.quantile(dcounts, [1/3,2/3], method="higher")).astype(int)
    dbin = np.searchsorted(cuts, dcounts, side="left")
    tbin = np.searchsorted(cuts, tcounts, side="left")
    dp = np.bincount(dbin, minlength=len(cuts)+1)/len(dbin)
    tp = np.bincount(tbin, minlength=len(cuts)+1)/len(tbin)
    assert (dp > 0).all() and (tp > 0).all()
    weights = dp[tbin]/tp[tbin]
    np.testing.assert_allclose(np.bincount(tbin,weights=weights)/weights.sum(), dp, atol=1e-12)
    masks = dict(full=np.ones(len(tcounts)), density_matched=weights)
    for j in range(len(cuts)+1): masks[f"density_bin_{j}"] = (tbin == j).astype(float)
    orig_choice = win(Q @ original_dev)
    coef = Q.T @ (np.eye(2)[orig_choice] - np.eye(2)[default]) / len(Q)
    drows, density_ap = [], {}
    for label, w in masks.items():
        x = np.empty((20,2))
        for k,m in enumerate(["lft","zs"]):
            for c in range(20): x[c,k] = ranked_ap(ranks[m][str(c+1)], ngt[c], w)
        support = ngt[:,w>0].sum(1)
        complete = bool((support>0).all())
        if label == "full":
            for i,m in enumerate(["lft","zs"]):
                np.testing.assert_allclose(x[:,i],old[f"test_{m}400"][0],atol=1e-8,rtol=0)
        density_ap[label] = dict(ap=[[float(v) if np.isfinite(v) else None for v in row] for row in x],
                                 gt=support.tolist())
        # No renormalization over surviving categories or inventories.
        gain = float(np.sum(x*coef)) if complete else None
        drows.append(dict(condition=label, images=int((w>0).sum()), weighted_images=float(w.sum()),
                          present_categories=int((support>0).sum()), full20_macro_available=complete,
                          mean_lft=float(x[:,0].mean()) if complete else None,
                          mean_zs=float(x[:,1].mean()) if complete else None, original_rule_gain=gain,
                          missing_categories="|".join(names[i] for i in np.flatnonzero(support==0))))
        print("DENSITY", drows[-1], flush=True)
    checks.append("Re-accumulated uniform-weight ranked-match AP reproduces all 40 original category APs to 1e-8.")
    checks.append("Density-matched test bin proportions equal development bin proportions to 1e-12.")
    csv_write(OUT / "density_summary.csv", drows)
    write(OUT / "density_details.json", dict(cutoffs=cuts.tolist(), dev_bin_proportions=dp.tolist(),
                                             test_bin_proportions=tp.tolist(),
                                             weight_ratios=(dp/tp).tolist(),dev_mean=float(dcounts.mean()),
                                             test_mean=float(tcounts.mean()),
                                             category_names=names, per_category=density_ap,
                                             limitations=plan["scope_limits"], intervals="not computed"))
    # Scope-safe chart: thresholds remain descriptive, no fitted recommendation.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10.8,4.2),sharey=True,layout="constrained")
    for ax, side in zip(axes, [400,800]):
        for pool in ["lft+zs", "zs+itc", "zs+itc+ota", "lft+zs+itc+ota"]:
            rr=[r for r in threshold_rows if r["pool"]==pool and r["side"]==side]
            ax.plot([r["min_dev_gain"] for r in rr],[r["gain"] for r in rr],marker="o",markersize=3,label=pool)
        ax.axhline(0,color="black",linewidth=.7)
        ax.set_title(f"{side} px content")
        ax.set_xlabel("Minimum development advantage (AP points)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Mean test gain over all 15,504 inventories (AP points)")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/"margin_sensitivity.png",dpi=170)
    plt.close(fig)
    checks.append("All output effects include retained-default inventories in the denominator.")
    write(OUT/"VALIDATION.json",dict(status="VERIFIED_WITH_SCOPE_LIMITS",checks=checks,
                                     elapsed_seconds=time.monotonic()-started,
                                     outputs={p.name:sha(p) for p in OUT.iterdir() if p.is_file()},
                                     no_gpu_used=True, no_remote_queue_changes=True))
    print("COMPLETE",official,"seconds",time.monotonic()-started,flush=True)


if __name__ == "__main__":
    main()
