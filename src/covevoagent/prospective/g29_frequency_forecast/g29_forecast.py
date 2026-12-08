#!/usr/bin/env python
"""G29 pass 2 - submission-date-aware lineage-frequency forecasting (the Abousamra endpoint).

At each analysis week W the corpus is rebuilt as "what a real-time system would have had":
a sequence collected in week c counts only if c + lag < W (lag = submission week - collection week).
From that corpus we estimate each lineage's current frequency and forecast it ~30 days ahead
(collection weeks [W+1, W+5)), then score against the post-hoc realized frequencies.

Forecasters
  carry_aware  : current frequency from the availability-aware corpus
  growth_aware : logit-linear extrapolation from two 8-week windows of the aware corpus
  carry_naive  : current frequency computed as if the whole database were available at W
                 (the leakage-prone convention) -- included to MEASURE the availability effect

Metrics per origin: MAE on frequency, MAE on logit, Spearman, top-5 Jaccard, top-1 hit.
Aggregated over origins with a bootstrap CI.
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
ORIGIN_START = date(2021, 6, 1)
ORIGIN_END = date(2025, 4, 1)
ORIGIN_STEP = 28                      # days between analysis dates
CUR_WEEKS = 8                         # current window: 56 days ending at W
GROWTH_WEEKS = 8                      # previous window used for the growth slope
FUT_WEEKS = 4                         # forecast horizon: 28 days, starting one week after W
MIN_FREQ = 0.005
MAX_UNIVERSE = 15
BOOT = 10_000
SEED = 20260914
EPOCH = date(1970, 1, 1)


def wk(d: date) -> int:
    return (d - EPOCH).days // 7


def load():
    with open(HERE / "availability_counts.pkl", "rb") as fh:
        d = pickle.load(fh)
    counts = defaultdict(Counter)          # cw -> Counter[(lag, lid)] -> n
    for (cw, lag, lid), v in d["counts"].items():
        counts[cw][(lag, lid)] = v
    inv = {v: k for k, v in d["lineage_id"].items()}
    return counts, inv


def window_counts(counts, w_lo, w_hi):
    """lineage -> n over collection weeks in [w_lo, w_hi), all submission lags included.

    NOTE: the stored counters are keyed by (lag, lid); they must be marginalised over lag
    here. The first version of this function returned them still keyed by (lag, lid), which
    silently produced all-zero frequencies downstream (MAE 0.0000, Jaccard 1.0000)."""
    out = Counter()
    for cw in range(w_lo, w_hi):
        c = counts.get(cw)
        if c:
            for (_lag, lid), n in c.items():
                out[lid] += n
    return out


def freq(raw, W=None):
    """lineage -> frequency; if W is given apply the availability rule c + lag < W"""
    tot = 0
    per = Counter()
    for (lag, lid), n in raw.items():
        if W is not None and raw is not None:
            pass
        per[lid] += n
        tot += n
    return per, tot


def freq_aware(raw_by_cw, w_lo, w_hi, W):
    per, tot = Counter(), 0
    for cw in range(w_lo, w_hi):
        for (lag, lid), n in raw_by_cw.get(cw, {}).items():
            if cw + lag < W:
                per[lid] += n
                tot += n
    return per, tot


def norm(per, tot, universe, smooth=False):
    """frequencies over the universe; smooth=True applies add-half smoothing so that
    log-scale metrics are not dominated by lineages absent from a window."""
    if not tot:
        return {l: 0.0 for l in universe}
    if smooth:
        k = len(universe)
        return {l: (per.get(l, 0) + 0.5) / (tot + 0.5 * k) for l in universe}
    return {l: per.get(l, 0) / tot for l in universe}


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def topk_set(d, k):
    return set(sorted(d, key=lambda x: (-d[x], x))[:k])


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else float("nan")


def main() -> int:
    counts, inv = load()
    origins = []
    d = ORIGIN_START
    while d <= ORIGIN_END:
        origins.append(d)
        d += timedelta(days=ORIGIN_STEP)

    rows = []
    for od in origins:
        W = wk(od)
        cur_lo, cur_hi = W - CUR_WEEKS, W
        prv_lo, prv_hi = W - CUR_WEEKS - GROWTH_WEEKS, W - CUR_WEEKS
        fut_lo, fut_hi = W + 1, W + 1 + FUT_WEEKS

        cur_all = window_counts(counts, cur_lo, cur_hi)
        prv_all = window_counts(counts, prv_lo, prv_hi)
        fut_all = window_counts(counts, fut_lo, fut_hi)
        cur_aw, cur_n = freq_aware(counts, cur_lo, cur_hi, W)
        prv_aw, prv_n = freq_aware(counts, prv_lo, prv_hi, W)

        n_cur_all = sum(cur_all.values())
        n_fut = sum(fut_all.values())
        if n_cur_all < 200 or n_fut < 200 or cur_n < 100:
            continue

        # universe: lineages at >= MIN_FREQ in the availability-aware current window
        u = [lid for lid, n in cur_aw.items() if n / cur_n >= MIN_FREQ]
        u = sorted(u, key=lambda l: -cur_aw[l])[:MAX_UNIVERSE]
        if len(u) < 3:
            continue

        f_cur = norm(cur_aw, cur_n, u)
        f_prv = norm(prv_aw, prv_n, u)
        f_fut = norm(fut_all, n_fut, u)
        f_naive = norm(cur_all, n_cur_all, u)
        s_cur = norm(cur_aw, cur_n, u, smooth=True)
        s_prv = norm(prv_aw, prv_n, u, smooth=True)
        s_fut = norm(fut_all, n_fut, u, smooth=True)
        s_naive = norm(cur_all, n_cur_all, u, smooth=True)

        # growth: smoothed-logit slope over the previous 8 weeks, projected 28 days ahead
        f_growth = {}
        for l in u:
            slope = logit(s_cur[l]) - logit(s_prv[l])
            f_growth[l] = 1 / (1 + np.exp(-(logit(s_cur[l]) + slope)))
        # renormalise the growth forecasts over the universe (they need not sum to 1)
        s = sum(f_growth.values())
        f_growth = {l: v / s for l, v in f_growth.items()}

        if sum(f_fut.values()) == 0 or sum(f_cur.values()) == 0 or sum(f_naive.values()) == 0:
            raise SystemExit(f"degenerate frequencies at origin {od}: refusing to report")
        if max(abs(f_naive[l] - f_fut[l]) for l in u) < 1e-12:
            raise SystemExit(f"naive estimate identical to the outcome at origin {od}: bug")

        def mae(a, b):
            return float(np.mean([abs(a[l] - b[l]) for l in u]))

        def mae_logit(a, b):
            return float(np.mean([abs(logit(a[l]) - logit(b[l])) for l in u]))

        def rho(a, b):
            x = np.array([a[l] for l in u]); y = np.array([b[l] for l in u])
            return float(spearmanr(x, y).statistic) if len(u) >= 3 else float("nan")

        top_fut = topk_set(f_fut, 5)
        rows.append({
            "origin": od.isoformat(), "n_universe": len(u),
            "n_cur_available": cur_n, "n_cur_eventual": n_cur_all,
            "share_available": round(cur_n / n_cur_all, 4),
            "n_future": n_fut,
            "carry_aware": {"mae": mae(f_cur, f_fut), "mae_logit": mae_logit(s_cur, s_fut),
                            "rho": rho(f_cur, f_fut), "top5_jaccard": jaccard(topk_set(f_cur, 5), top_fut),
                            "top1_hit": int(sorted(f_cur, key=lambda l: -f_cur[l])[0]
                                            == sorted(f_fut, key=lambda l: -f_fut[l])[0])},
            "growth_aware": {"mae": mae(f_growth, f_fut), "mae_logit": mae_logit(f_growth, s_fut),
                             "rho": rho(f_growth, f_fut), "top5_jaccard": jaccard(topk_set(f_growth, 5), top_fut),
                             "top1_hit": int(sorted(f_growth, key=lambda l: -f_growth[l])[0]
                                             == sorted(f_fut, key=lambda l: -f_fut[l])[0])},
            "carry_naive": {"mae": mae(f_naive, f_fut), "mae_logit": mae_logit(s_naive, s_fut),
                            "rho": rho(f_naive, f_fut), "top5_jaccard": jaccard(topk_set(f_naive, 5), top_fut),
                            "top1_hit": int(sorted(f_naive, key=lambda l: -f_naive[l])[0]
                                            == sorted(f_fut, key=lambda l: -f_fut[l])[0]),
                            "estimate_gap_vs_aware": float(np.mean([abs(f_naive[l] - f_cur[l]) for l in u]))},
        })

    keys = ["mae", "mae_logit", "rho", "top5_jaccard", "top1_hit"]
    summary = {}
    rng = np.random.default_rng(SEED)
    for f_name in ("carry_aware", "growth_aware", "carry_naive"):
        s = {}
        for k in keys:
            v_all = np.array([r[f_name][k] for r in rows], dtype=float)
            v = v_all[np.isfinite(v_all)]
            idx = rng.integers(0, len(v), (BOOT, len(v)))
            bs = v[idx].mean(axis=1)
            s[k] = {"mean": round(float(v.mean()), 4),
                    "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                    "n_origins_used": int(len(v)), "n_skipped": int(len(v_all) - len(v))}
        summary[f_name] = s
    summary["availability"] = {
        "share_available_current_window_mean": round(float(np.mean([r["share_available"] for r in rows])), 4),
        "n_origins": len(rows),
    }
    deltas = {}
    for k in keys:
        a = np.array([r["carry_aware"][k] for r in rows], float)
        n = np.array([r["carry_naive"][k] for r in rows], float)
        ok = np.isfinite(a) & np.isfinite(n)
        a, n = a[ok], n[ok]
        d = n - a
        idx = rng.integers(0, len(d), (BOOT, len(d)))
        bs = d[idx].mean(axis=1)
        deltas[k] = {"naive_minus_aware": round(float(d.mean()), 4),
                     "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                     "n_origins_used": int(len(d))}
    gaps = np.array([r["carry_naive"]["estimate_gap_vs_aware"] for r in rows], float)
    deltas["estimate_gap_abs"] = {"mean": round(float(gaps.mean()), 4),
                                  "ci95": [round(float(np.percentile(gaps[rng.integers(0, len(gaps), (BOOT, len(gaps)))].mean(axis=1), 2.5)), 4),
                                           round(float(np.percentile(gaps[rng.integers(0, len(gaps), (BOOT, len(gaps)))].mean(axis=1), 97.5)), 4)]}

    out = {"design": {"origins": len(rows), "origin_start": ORIGIN_START.isoformat(),
                      "origin_end": ORIGIN_END.isoformat(), "step_days": ORIGIN_STEP,
                      "current_window_weeks": CUR_WEEKS, "horizon_weeks": FUT_WEEKS,
                      "min_freq": MIN_FREQ, "max_universe": MAX_UNIVERSE,
                      "availability_rule": "collection week c counts at analysis week W iff c + lag < W",
                      "bootstrap": BOOT, "seed": SEED},
           "summary": summary, "availability_effect_naive_minus_aware": deltas, "per_origin": rows}
    (HERE / "g29_forecast.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"n_origins": len(rows), "summary": summary,
                      "availability_effect": deltas}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
