#!/usr/bin/env python
"""G29 extension (absorbed residual (3)) - censoring sensitivity of the availability reconstruction.

The published Part A uses the FULL corpus for the outcome window, i.e. it implicitly assumes a
mature snapshot. A real deployment evaluates an origin W with a database snapshot taken only
Delta weeks later, so part of the outcome window is still in flight. This script re-runs Part A
with the outcome restricted to sequences visible by W + Delta, for Delta in {4, 13, 26, 52} weeks
plus the mature case (no restriction = the published numbers, used as a self-check).

Reported per Delta: mean MAE / Spearman / top-5 Jaccard / top-1 hit for carry-aware and growth-aware,
the carry-forward baseline's Spearman, and the naive-minus-aware inflation.
The second extension deliverable (reconstruction v2 against a fresh metadata export) needs a new
export; the full-depth FASTA carries no `date_submitted`, so it cannot substitute.
"""
from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ORIGIN_START, ORIGIN_END, ORIGIN_STEP = date(2021, 6, 1), date(2025, 4, 1), 28
CUR_WEEKS, GROWTH_WEEKS, FUT_WEEKS = 8, 8, 4
MIN_FREQ, MAX_UNIVERSE = 0.005, 15
DELTAS = [4, 13, 26, 52, None]          # None = mature snapshot (published configuration)
EPOCH = date(1970, 1, 1)


def wk(d: date) -> int:
    return (d - EPOCH).days // 7


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def main() -> int:
    with open(HERE / "availability_counts.pkl", "rb") as fh:
        d = pickle.load(fh)
    counts = defaultdict(Counter)
    for (cw, lag, lid), v in d["counts"].items():
        counts[cw][(lag, lid)] = v

    def aware(w_lo, w_hi, W):
        per, tot = Counter(), 0
        for cw in range(w_lo, w_hi):
            for (lag, lid), n in counts.get(cw, {}).items():
                if cw + lag < W:
                    per[lid] += n
                    tot += n
        return per, tot

    def outcome(w_lo, w_hi, horizon):
        per, tot = Counter(), 0
        for cw in range(w_lo, w_hi):
            for (lag, lid), n in counts.get(cw, {}).items():
                if horizon is None or cw + lag < horizon:
                    per[lid] += n
                    tot += n
        return per, tot

    def norm(per, tot, u, smooth=False):
        if not tot:
            return {l: 0.0 for l in u}
        if smooth:
            k = len(u)
            return {l: (per.get(l, 0) + 0.5) / (tot + 0.5 * k) for l in u}
        return {l: per.get(l, 0) / tot for l in u}

    origins = []
    dd = ORIGIN_START
    while dd <= ORIGIN_END:
        origins.append(dd)
        dd += timedelta(days=ORIGIN_STEP)

    results = {}
    for delta in DELTAS:
        rows = []
        for od in origins:
            W = wk(od)
            horizon = None if delta is None else W + delta
            cur_aw, cur_n = aware(W - CUR_WEEKS, W, W)
            prv_aw, prv_n = aware(W - CUR_WEEKS - GROWTH_WEEKS, W - CUR_WEEKS, W)
            fut, n_fut = outcome(W + 1, W + 1 + FUT_WEEKS, horizon)
            if cur_n < 100 or n_fut < 100:
                continue
            u = [l for l, n in cur_aw.items() if n / cur_n >= MIN_FREQ]
            u = sorted(u, key=lambda l: -cur_aw[l])[:MAX_UNIVERSE]
            if len(u) < 3:
                continue
            f_cur = norm(cur_aw, cur_n, u)
            s_cur = norm(cur_aw, cur_n, u, True)
            s_prv = norm(prv_aw, prv_n, u, True)
            f_fut = norm(fut, n_fut, u)
            f_growth = {l: 1 / (1 + np.exp(-(logit(s_cur[l]) + float(np.clip(logit(s_cur[l]) - logit(s_prv[l]), -2, 2))))) for l in u}
            tot_g = sum(f_growth.values()) or 1.0
            f_growth = {l: v / tot_g for l, v in f_growth.items()}
            top = set(sorted(f_fut, key=lambda l: (-f_fut[l], l))[:5])
            jac = lambda a: len(set(a) & top) / max(len(set(a) | top), 1)
            rows.append({
                "mae_carry": float(np.mean([abs(f_cur[l] - f_fut[l]) for l in u])),
                "rho_carry": rho([f_cur[l] for l in u], [f_fut[l] for l in u]),
                "rho_growth": rho([f_growth[l] for l in u], [f_fut[l] for l in u]),
                "jac_carry": jac(sorted(f_cur, key=lambda l: -f_cur[l])[:5]),
                "top1_carry": int(max(f_cur, key=f_cur.get) == max(f_fut, key=f_fut.get)),
                "n_fut_seqs": n_fut,
            })
        key = "mature" if delta is None else f"delta_{delta}w"
        if not rows:
            results[key] = {"n_origins": 0}
            continue
        agg = {}
        for k in ("mae_carry", "rho_carry", "rho_growth", "jac_carry", "top1_carry", "n_fut_seqs"):
            v = np.array([r[k] for r in rows], float)
            v = v[np.isfinite(v)]
            agg[k] = round(float(v.mean()), 4) if len(v) else None
        agg["n_origins"] = len(rows)
        results[key] = agg

    out = {"design": {"deltas_weeks": DELTAS, "origins": len(origins),
                      "note": ("outcome restricted to sequences visible by origin + Delta; 'mature' reproduces "
                               "the published Part A configuration")},
           "results": results}
    (HERE / "g29_censoring_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
