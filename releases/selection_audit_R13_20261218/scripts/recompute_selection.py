#!/usr/bin/env python3
"""Recompute per-inventory model selection results from the released AP arrays.

This script performs CPU-only analysis. It does not load models or dataset images.
Run from any working directory with NumPy installed:

    python scripts/recompute_selection.py

Outputs are written to a new timestamped directory under results/recomputed/.
"""
from __future__ import annotations

import csv
import itertools
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
EPS = 1e-10
POOLS = [
    ["lft", "zs"],
    ["zs", "itc"],
    ["zs", "itc", "ota"],
    ["lft", "zs", "itc", "ota"],
]
INVENTORIES = np.asarray(list(itertools.combinations(range(20), 5)), dtype=np.int64)
assert INVENTORIES.shape == (15504, 5)


def first_argmax(values: np.ndarray) -> np.ndarray | int:
    """Match the study's deterministic first-model tie rule."""
    return np.argmax(values >= np.max(values, axis=-1, keepdims=True) - EPS, axis=-1)


def read_arrays():
    base = np.load(DATA / "table3_ap_arrays.npz")
    expanded = np.load(DATA / "expanded_pool_ap_arrays.npz")
    # Original four-model pool order in the archived Table 3 arrays.
    old_models = ["lft", "zs", "yolo", "itc"]
    for side in (400, 800):
        for split in ("dev", "test"):
            stack = np.stack([base[f"{split}_{m}{side}"] for m in old_models], axis=-1)
            yield (split, side, old_models, stack)
        # Expanded arrays use [L-ft, ZS, YOLO, ITC-OVAD, OTA-Det-L].
        yield ("dev", side, ["lft", "zs", "yolo", "itc", "ota"], expanded[f"dev{side}"])
        yield ("test", side, ["lft", "zs", "yolo", "itc", "ota"], expanded[f"test{side}"])


def summarize(test: np.ndarray, choices: np.ndarray, default_id: int):
    # test has [point estimate, paired image-bootstrap draws, class, model].
    # Each inventory score is the unweighted mean AP across its five classes.
    inventory_scores = test[:, INVENTORIES, :].mean(axis=2)
    row_index = np.arange(len(INVENTORIES))
    gain_by_inventory = inventory_scores[0, row_index, choices] - inventory_scores[0, :, default_id]
    gain = float(gain_by_inventory.mean())
    # Linear coefficients apply identically to every paired bootstrap draw.
    coef = np.zeros((20, test.shape[-1]), dtype=np.float64)
    for cats, chosen in zip(INVENTORIES, choices):
        coef[cats, chosen] += 1.0 / (5 * len(INVENTORIES))
        coef[cats, default_id] -= 1.0 / (5 * len(INVENTORIES))
    draws = np.einsum("bcm,cm->b", test[1:], coef)
    ci_low, ci_high = np.quantile(draws, [0.025, 0.975])
    switched = choices != default_id
    return {
        "gain": gain,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "switches": int(switched.sum()),
        "harmful": int((switched & (gain_by_inventory < -EPS)).sum()),
        "helpful": int((switched & (gain_by_inventory > EPS)).sum()),
        "selected": np.bincount(choices, minlength=test.shape[-1]).tolist(),
    }, gain_by_inventory


def main():
    arrays = {(s, n): (models, values) for s, n, models, values in read_arrays()}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = RESULTS / "recomputed" / stamp
    outdir.mkdir(parents=True, exist_ok=False)
    summary_rows = []
    inventory_rows = []

    for pool in POOLS:
        for side in (400, 800):
            dev_models, dev_all = arrays[("dev", side)]
            test_models, test_all = arrays[("test", side)]
            ids = [dev_models.index(name) for name in pool]
            test_ids = [test_models.index(name) for name in pool]
            dev = np.take(dev_all[0], ids, axis=-1)
            test = np.take(test_all, test_ids, axis=-1)
            # Apply the fixed per-inventory selection rule at the matching content size.
            inventory_dev = dev[INVENTORIES].mean(axis=1)
            choices = first_argmax(inventory_dev)

            # Compare against both protocol baselines: global winner at 800 px,
            # and global winner at the evaluated content size.
            dev800_models, dev800_all = arrays[("dev", 800)]
            default_800 = int(first_argmax(np.asarray([
                dev800_all[0, :, dev800_models.index(name)].mean() for name in pool
            ])))
            default_at_size = int(first_argmax(dev.mean(axis=0)))
            for baseline, default_id in (("dev800", default_800), ("actual_size_dev", default_at_size)):
                result, gains = summarize(test, choices, default_id)
                summary_rows.append({
                    "pool": "+".join(pool), "side": side, "baseline": baseline,
                    "default": pool[default_id], **{k: result[k] for k in
                    ("gain", "ci_low", "ci_high", "switches", "harmful", "helpful")},
                    "selected": ";".join(f"{m}={n}" for m, n in zip(pool, result["selected"])),
                })
                if baseline == "dev800":
                    for inv, choice, advantage, test_gain in zip(
                        INVENTORIES, choices,
                        inventory_dev[np.arange(len(INVENTORIES)), choices]
                        - inventory_dev[:, default_id], gains,
                    ):
                        inventory_rows.append({
                            "pool": "+".join(pool), "side": side,
                            "inventory_category_ids_1based": "-".join(str(i + 1) for i in inv),
                            "default": pool[default_id], "chosen": pool[int(choice)],
                            "development_advantage_ap": float(advantage),
                            "test_gain_ap": float(test_gain),
                        })

    for filename, rows in (("pool_summary.csv", summary_rows), ("inventory_decisions.csv", inventory_rows)):
        with (outdir / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Guard the reported primary negative result against accidental data/order drift.
    primary = next(r for r in summary_rows if r["pool"] == "lft+zs" and r["side"] == 400 and r["baseline"] == "dev800")
    if not (abs(primary["gain"] - (-0.39727804958729657)) < 1e-9 and primary["switches"] == 3479):
        raise RuntimeError(f"Primary result did not match the archived value: {primary}")
    print(f"Wrote {outdir}")
    print(f"Primary DIOR result: gain={primary['gain']:.9f} AP, 95% paired-bootstrap CI "
          f"[{primary['ci_low']:.9f}, {primary['ci_high']:.9f}], switches={primary['switches']}")


if __name__ == "__main__":
    main()
