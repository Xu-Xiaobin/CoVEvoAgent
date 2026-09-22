#!/usr/bin/env python
"""G29 pass 3 - mutation-level frequency forecasting WITH the frozen model, true availability.

Part A (g29_forecast.py) established the lineage-level result from 18.5M metadata rows. Part B asks
the question our model can actually enter: at a real analysis date, do the frozen scores add anything
to carry-forward / growth when forecasting the frequency of individual RBD substitutions 90 days ahead?

Data: the 2026 GISAID batch manifest (8,949 sequences with RBD mutation lists) joined to its metadata
by EPI_ISL, which carries `date_submitted` -- so availability here is exact, not modelled.
Horizon is 90 days because the batch's submission lag (median 27 d, p90 120 d) makes a 30-day horizon
unidentifiable in this subsample.

Forecasters: carry_aware, growth_aware (value forecasts, scored with MAE);
             dapt_pllr and v3_composite (frozen scores, rank-only);
             hybrid (mean rank of growth and dapt_pllr).
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from covevoagent import paths

LEG = paths.output_dir() / "prospective/prospective_leg"
HERE = Path(__file__).resolve().parent
MANIFEST = LEG / "g16/batch_manifest.tsv"
BATCHMETA = LEG / "data/gisaid_metadata.tsv"
SCORES = LEG / "g16/scores.tsv"
PREREG = LEG / "prereg_v2/frozen_predictions_v2.json"

ORIGINS = [date(2024, 12, 1), date(2025, 3, 1), date(2025, 6, 1), date(2025, 9, 1), date(2025, 12, 1)]
WIN = 90              # days, current and future windows
MIN_FREQ = 0.01
MAX_UNIVERSE = 40
BOOT = 10_000
SEED = 20260914


def main() -> int:
    rows = []
    sub = {r["gisaid_epi_isl"]: r.get("date_submitted", "") for r in
           csv.DictReader(open(BATCHMETA), delimiter="\t")}
    for r in csv.DictReader(open(MANIFEST), delimiter="\t"):
        d = r.get("collection_date", "")
        s = sub.get(r["sequence_id"], "")
        try:
            cd, sd = date.fromisoformat(d), date.fromisoformat(s)
        except Exception:
            continue
        rows.append({"id": r["sequence_id"], "col": cd, "sub": sd,
                     "muts": [m for m in r["mutations"].split(";") if m]})
    sc = {r["mutation"]: r for r in csv.DictReader(open(SCORES), delimiter="\t")}
    z = json.load(open(PREREG))["z_references"]

    def comp(s):
        return ((float(s["v3_ACE2_binding"]) - z["ACE2_binding"]["mean"]) / z["ACE2_binding"]["std"]
                + (float(s["v3_RBD_expression"]) - z["RBD_expression"]["mean"]) / z["RBD_expression"]["std"]
                + (float(s["v3_LY_CoV1404_escape"]) - z["LY_CoV1404_escape"]["mean"]) / z["LY_CoV1404_escape"]["std"])

    def wcount(lo: date, hi: date, avail_before: date | None = None):
        per, tot = Counter(), 0
        for r in rows:
            if lo <= r["col"] < hi and (avail_before is None or r["sub"] < avail_before):
                for m in r["muts"]:
                    per[m] += 1
                tot += 1
        return per, tot

    def logit(p):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    def norm(per, tot, u, smooth=False):
        if not tot:
            return {m: 0.0 for m in u}
        if smooth:
            k = len(u)
            return {m: (per.get(m, 0) + 0.5) / (tot + 0.5 * k) for m in u}
        return {m: per.get(m, 0) / tot for m in u}

    out_rows = []
    for od in ORIGINS:
        cur_lo, cur_hi = od - timedelta(days=WIN), od
        prv_lo, prv_hi = od - timedelta(days=2 * WIN), cur_lo
        fut_lo, fut_hi = od + timedelta(days=1), od + timedelta(days=1 + WIN)
        cur_aw, n_aw = wcount(cur_lo, cur_hi, avail_before=od)
        cur_all, n_all = wcount(cur_lo, cur_hi)
        prv_aw, n_prv = wcount(prv_lo, prv_hi, avail_before=od)
        fut_all, n_fut = wcount(fut_lo, fut_hi)
        if n_aw < 50 or n_fut < 50 or n_all < 100:
            continue
        u = [m for m, n in cur_aw.items() if n / n_aw >= MIN_FREQ and m in sc]
        u = sorted(u, key=lambda m: (-cur_aw[m], m))[:MAX_UNIVERSE]
        if len(u) < 5:
            continue
        f_cur, f_prv = norm(cur_aw, n_aw, u), norm(prv_aw, n_prv, u)
        s_cur, s_prv = norm(cur_aw, n_aw, u, True), norm(prv_aw, n_prv, u, True)
        f_fut = norm(fut_all, n_fut, u)
        # growth: logit-space slope projected 90 days ahead. The slope is CLIPPED to +/-1.5 logits
        # per window: unclipped extrapolation explodes during lineage turnover (the first run gave
        # MAE 0.92 with forecasts pinned at 0/1), which would have been reported as a "model" result
        # rather than an artefact of the extrapolation.
        SLOPE_CAP = 1.5
        f_growth = {}
        for m in u:
            slope = float(np.clip(logit(s_cur[m]) - logit(s_prv[m]), -SLOPE_CAP, SLOPE_CAP))
            f_growth[m] = 1 / (1 + np.exp(-(logit(s_cur[m]) + slope)))
        # NOTE: no renormalisation here. At mutation level the "frequency" is a carrier rate
        # (carriers / sequences), so the universe sums to the mean mutation count per sequence
        # (~38), not to 1; dividing by that sum made every forecast ~38x too small and produced
        # a spurious MAE of 0.92 in the first run. Lineage frequencies (Part A) DO sum to 1,
        # which is why the same line was harmless there.
        model = {m: float(sc[m]["dapt_pllr"]) for m in u}
        v3c = {m: comp(sc[m]) for m in u}
        # hybrid: mean rank of the growth forecast and the model score
        rg, rm = rankdata([f_growth[m] for m in u]), rankdata([model[m] for m in u])
        f_hyb = {m: float(rg[i] + rm[i]) for i, m in enumerate(u)}

        def rho(a, b):
            x = np.array([a[m] for m in u]); y = np.array([b[m] for m in u])
            return float(spearmanr(x, y).statistic) if np.std(x) and np.std(y) else float("nan")

        def mae(a, b):
            return float(np.mean([abs(a[m] - b[m]) for m in u]))

        def topk(d, k=5):
            return set(sorted(d, key=lambda x: (-d[x], x))[:k])

        tf = topk(f_fut)
        rec = {"origin": od.isoformat(), "n_universe": len(u), "n_current_available": n_aw,
               "n_current_eventual": n_all, "share_available": round(n_aw / n_all, 4), "n_future": n_fut,
               "carry": {"mae": mae(f_cur, f_fut), "rho": rho(f_cur, f_fut),
                         "top5_jaccard": len(topk(f_cur) & tf) / len(topk(f_cur) | tf),
                         "top1_hit": int(max(f_cur, key=f_cur.get) == max(f_fut, key=f_fut.get))},
               "growth": {"mae": mae(f_growth, f_fut), "rho": rho(f_growth, f_fut),
                          "top5_jaccard": len(topk(f_growth) & tf) / len(topk(f_growth) | tf),
                          "top1_hit": int(max(f_growth, key=f_growth.get) == max(f_fut, key=f_fut.get))},
               "dapt_pllr": {"rho": rho(model, f_fut),
                             "top5_jaccard": len(topk(model) & tf) / len(topk(model) | tf),
                             "top1_hit": int(max(model, key=model.get) == max(f_fut, key=f_fut.get))},
               "v3_composite": {"rho": rho(v3c, f_fut),
                                "top5_jaccard": len(topk(v3c) & tf) / len(topk(v3c) | tf),
                                "top1_hit": int(max(v3c, key=v3c.get) == max(f_fut, key=f_fut.get))},
               "hybrid_growth_plus_model": {"rho": rho(f_hyb, f_fut),
                                            "top5_jaccard": len(topk(f_hyb) & tf) / len(topk(f_hyb) | tf),
                                            "top1_hit": int(max(f_hyb, key=f_hyb.get) == max(f_fut, key=f_fut.get))}}
        out_rows.append(rec)

    rng = np.random.default_rng(SEED)
    summary = {}
    for name in ("carry", "growth", "dapt_pllr", "v3_composite", "hybrid_growth_plus_model"):
        s = {}
        for k in ("mae", "rho", "top5_jaccard", "top1_hit"):
            v = np.array([r[name].get(k, np.nan) for r in out_rows], float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            bs = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(axis=1)
            s[k] = {"mean": round(float(v.mean()), 4),
                    "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                    "n_origins": int(len(v))}
        summary[name] = s
    result = {"design": {"origins": len(out_rows), "horizon_days": WIN, "window_days": WIN,
                         "min_freq": MIN_FREQ, "max_universe": MAX_UNIVERSE,
                         "availability_rule": "submitted strictly before the analysis date",
                         "note": "90-day horizon because this batch's submission lag is median 27 d / p90 120 d"},
              "summary": summary, "per_origin": out_rows}
    (HERE / "g29b_mutation_forecast.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"n_origins": len(out_rows),
                      "per_origin_brief": [{k: r[k] for k in ("origin", "n_universe", "share_available", "n_future")} for r in out_rows],
                      "summary": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
