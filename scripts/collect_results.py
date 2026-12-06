"""Aggregate multi-seed CrystalFormer results from runs/ and compare against paper baselines.

Usage:
    python scripts/collect_results.py --runs_dir runs
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

BASELINES = {
    "optb":  {"ALIGNN": 0.1241, "Matformer": 0.1392, "PotNet": 0.1216},
    "mbj":   {"ALIGNN": 0.3342, "Matformer": 0.3080, "PotNet": 0.2883},
    "tote":  {"ALIGNN": 0.0311, "Matformer": 0.0357, "PotNet": 0.0296},
    "eform": {"ALIGNN": 0.0305, "Matformer": 0.0321, "PotNet": 0.0283},
    "ehull": {"ALIGNN": 0.0667, "Matformer": 0.0670, "PotNet": 0.0558},
}


def main():
    ap = argparse.ArgumentParser(description="Aggregate CrystalFormer multi-seed results.")
    ap.add_argument("--runs_dir", default="runs")
    args = ap.parse_args()

    groups: dict[tuple[str, str], list[dict]] = {}
    for d in sorted(glob.glob(os.path.join(args.runs_dir, "*"))):
        res_path = os.path.join(d, "result.json")
        if not os.path.exists(res_path):
            continue
        name = os.path.basename(d)
        m = re.match(r"^(eform|optb|tote|ehull|mbj)_(.+)_s(\d+)$", name)
        if not m:
            continue
        task, arm, seed = m.group(1), m.group(2), int(m.group(3))
        with open(res_path) as f:
            r = json.load(f)
        h = r.get("history", [])
        sec = float(np.median([x["sec"] for x in h[1:]])) if len(h) > 1 else float("nan")
        groups.setdefault((task, arm), []).append(
            dict(seed=seed, val=r["best_val_mae"], test=r["test_mae"], params=r["params"], sec=sec)
        )

    if not groups:
        print(f"No completed runs found under {args.runs_dir}/")
        return

    for task in ("optb", "mbj", "tote", "eform", "ehull"):
        arms = sorted(a for (t, a) in groups if t == task)
        if not arms:
            continue
        b = BASELINES[task]
        print(f"\n=== {task}  (ALIGNN={b['ALIGNN']:.4f} | Matformer={b['Matformer']:.4f} | PotNet={b['PotNet']:.4f}) ===")
        print(f"{'arm':20s} {'n':>2s} {'params':>7s} {'val MAE':>17s} {'test MAE':>17s} {'vs PotNet':>10s} {'s/ep':>6s}")
        for arm in arms:
            rows = sorted(groups[(task, arm)], key=lambda x: x["seed"])
            vals = np.array([x["val"] for x in rows])
            tests = np.array([x["test"] for x in rows])
            mu_v, sd_v = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)
            mu_t, sd_t = tests.mean(), (tests.std(ddof=1) if len(tests) > 1 else 0.0)
            dp = (mu_t - b["PotNet"]) / b["PotNet"] * 100.0
            sec = np.nanmean([x["sec"] for x in rows])
            p_m = rows[0]["params"] / 1e6
            fv = f"{mu_v:.4f}±{sd_v:.4f}" if len(vals) > 1 else f"{mu_v:.4f}"
            ft = f"{mu_t:.4f}±{sd_t:.4f}" if len(tests) > 1 else f"{mu_t:.4f}"
            print(f"{arm:20s} {len(rows):2d} {p_m:6.2f}M {fv:>17s} {ft:>17s} {dp:+9.2f}% {sec:6.1f}")


if __name__ == "__main__":
    main()
