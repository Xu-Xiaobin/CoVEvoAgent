#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G40 arm A2 — evaluate the two arms once, with the declared paired bootstrap and stop-loss.

Arms: ancestral (substitution placed on the Wuhan RBD) and background (placed on the 2025 era's modal
RBD). Identical candidates, identical mutation sets, identical channel — only the background differs,
and the comparison is **paired** on the candidate haplotypes, so the CI is on the difference rather
than on two independently-bootstrapped correlations.

Usage:  python armA2_evaluate.py [--boot 4000]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
from covevoagent import paths

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "armA2_candidates.tsv"
SCORES = HERE / "armA2_scores.tsv"
FROZEN = HERE / "g40_armA2_frozen.json"
OUT = HERE / "g40_armA2_results.json"

ASSAYS = ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape")


def rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    out = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        out[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty(len(a), float)
    r[order] = out
    return r


def ready(a: np.ndarray) -> np.ndarray:
    r = rankdata(np.asarray(a, float))
    r = r - r.mean()
    n = np.linalg.norm(r)
    return r / n if n > 0 else np.full_like(r, np.nan)


def spearman(x, y) -> float:
    rx, ry = ready(np.asarray(x, float)), ready(np.asarray(y, float))
    if np.isnan(rx).any() or np.isnan(ry).any():
        return float("nan")
    return float(np.dot(rx, ry))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()

    frozen = json.loads(FROZEN.read_text())
    scores = {r["mutation"]: r for r in csv.DictReader(open(SCORES), delimiter="\t")}
    cands = list(csv.DictReader(open(CANDIDATES), delimiter="\t"))

    rows = []
    for c in cands:
        muts = [m for m in c["mutations"].split(";") if m]
        arm_vals = {"ancestral": [], "background": []}
        reanchored = 0
        for m in muts:
            s = scores.get(m)
            if s is None:
                continue
            if s["reanchored"] == "1":
                reanchored += 1
            for arm, col in (("ancestral", "ancestral_pllr"), ("background", "background_pllr")):
                v = s[col]
                if v not in ("", "None"):
                    arm_vals[arm].append(float(v))
        rec = {"fate": float(c["fate"]), "peak_past": float(c["peak_past"]),
               "recent_growth": float(c["recent_growth"]), "n_mut": int(c["n_mut"]),
               "reanchored_muts": reanchored, "n_scored": len(arm_vals["ancestral"])}
        for arm in arm_vals:
            rec[arm] = statistics.fmean(arm_vals[arm]) if len(arm_vals[arm]) >= 2 else None
        rows.append(rec)

    both = [r for r in rows if r["ancestral"] is not None and r["background"] is not None]
    print(f"candidates: {len(rows)}; with both arms scored: {len(both)}")
    y = np.array([r["fate"] for r in both])
    xa = np.array([r["ancestral"] for r in both])
    xb = np.array([r["background"] for r in both])

    rho_a, rho_b = spearman(xa, y), spearman(xb, y)
    delta = rho_b - rho_a

    rng = np.random.default_rng(20260916)
    n = len(both)
    da, db = [], []
    for _ in range(args.boot):
        idx = rng.integers(0, n, n)
        ra, rb = spearman(xa[idx], y[idx]), spearman(xb[idx], y[idx])
        if not math.isnan(ra) and not math.isnan(rb):
            da.append(ra)
            db.append(rb)
    delta_boot = np.array(db) - np.array(da)
    ci = (float(np.percentile(delta_boot, 2.5)), float(np.percentile(delta_boot, 97.5)))

    def recall10(x, yv, k=10, top=5):
        order = np.argsort(-np.asarray(x))
        best = set(np.argsort(-np.asarray(yv))[:top])
        return len(set(order[:k]) & best) / max(1, len(best))

    baselines = {}
    for name, key in (("peak_past", "peak_past"), ("recent_growth", "recent_growth"), ("n_mut", "n_mut")):
        v = np.array([r[key] for r in both])
        baselines[name] = {"spearman": round(spearman(v, y), 4), "recall@10": round(recall10(v, y), 4)}

    # the mechanism stratum: candidates carrying at least one re-anchored substitution
    re_rows = [r for r in both if r["reanchored_muts"] > 0]
    stratum = None
    if len(re_rows) >= 20:
        yr = np.array([r["fate"] for r in re_rows])
        stratum = {"n": len(re_rows),
                   "ancestral": round(spearman([r["ancestral"] for r in re_rows], yr), 4),
                   "background": round(spearman([r["background"] for r in re_rows], yr), 4)}

    result = {
        "prereg_version": frozen["prereg_version"],
        "design": frozen["design"],
        "n_candidates": len(rows), "n_both_arms": len(both),
        "n_reanchored_pairs": frozen["counts"]["n_reanchored"],
        "n_skipped_mutant_on_background": frozen["counts"]["n_skipped_mutant_on_background"],
        "score_level": {
            "ancestral_mean_pllr": round(float(xa.mean()), 3),
            "background_mean_pllr": round(float(xb.mean()), 3),
            "reading": ("the background arm is systematically less disruptive (the substitution is "
                        "scored against the residues that actually circulate) - a mechanism check, not "
                        "an increment"),
        },
        "arms": {
            "ancestral": {"spearman": round(rho_a, 4), "recall@10": round(recall10(xa, y), 4)},
            "background": {"spearman": round(rho_b, 4), "recall@10": round(recall10(xb, y), 4)},
        },
        "paired_delta_rho": round(delta, 4),
        "paired_ci95": [round(ci[0], 4), round(ci[1], 4)],
        "n_boot": len(delta_boot),
        "baselines": baselines,
        "reanchored_stratum": stratum,
        "stop_loss": {},
    }
    r1 = not (ci[0] > 0)
    result["stop_loss"]["R1_fires"] = r1
    if stratum:
        result["stop_loss"]["R2_fires"] = bool(stratum["background"] < stratum["ancestral"])
    best_baseline = max(baselines.values(), key=lambda d: d["spearman"])["spearman"]
    result["stop_loss"]["best_baseline_spearman"] = best_baseline
    result["stop_loss"]["verdict"] = (
        "R1 fires: the paired CI of delta-rho includes 0, so the background-aware score is not shipped "
        "and the negative is published" if r1 else
        "R1 does not fire; read the per-arm table and the baseline comparison before claiming anything")
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("arms", "paired_delta_rho", "paired_ci95", "baselines",
                       "reanchored_stratum", "stop_loss")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
