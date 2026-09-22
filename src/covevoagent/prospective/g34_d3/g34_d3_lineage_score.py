#!/usr/bin/env python
"""G34 deliverable D3 - lineage-level aggregate model score (absorbed from the G29 residual list).

G29 Part A could only compare carry-forward against growth at lineage level, because no model score
existed for a lineage. D3 supplies one: a lineage's *characteristic* mutations (present in >=50% of
that lineage's sequences) are scored with the frozen models, and their mean becomes the lineage score.
The question G29 left open is then answerable: does the model add anything to LINEAGE-frequency
forecasting?

Data: the full-depth prospective export manifest (131,381 sequences, 2025-07-10 -> 2026-09-01) with
Nextclade lineage labels and RBD mutation lists, plus the frozen per-mutation scores from G16.
Availability caveat (stated, not hidden): this FASTA-only export carries no `date_submitted`, so the
analysis uses collection dates only; G29 measured that this convention inflates apparent skill
(rho +0.175 for the persistence baseline), so the baseline numbers here are optimistic and the
comparison is therefore conservative FOR THE MODEL.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

LEG = paths.output_dir() / "prospective/prospective_leg"
HERE = Path(__file__).resolve().parent
MANIFEST = LEG / "full_export/g16/batch_manifest.tsv"
SCORES = LEG / "full_export/g16/scores.tsv"
PAYLOAD = LEG / "prereg_v2/frozen_predictions_v2.json"

ORIGINS = [date(2025, 9, 1), date(2025, 11, 1), date(2026, 1, 1), date(2026, 3, 1)]
WIN = 90            # days for the current and the previous window
FUT = 90            # days ahead
MIN_LIN_FREQ = 0.01
MIN_SEQS = 20
CHAR_THRESHOLD = 0.5
MIN_CHAR_MUTS = 3


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def main() -> int:
    sc = {r["mutation"]: r for r in csv.DictReader(open(SCORES), delimiter="\t")}
    zref = json.loads(PAYLOAD.read_text())["z_references"]

    def comp(s):
        return ((float(s["v3_ACE2_binding"]) - zref["ACE2_binding"]["mean"]) / zref["ACE2_binding"]["std"]
                + (float(s["v3_RBD_expression"]) - zref["RBD_expression"]["mean"]) / zref["RBD_expression"]["std"]
                + (float(s["v3_LY_CoV1404_escape"]) - zref["LY_CoV1404_escape"]["mean"]) / zref["LY_CoV1404_escape"]["std"])

    rows = []
    for r in csv.DictReader(open(MANIFEST), delimiter="\t"):
        try:
            cd = date.fromisoformat(r["collection_date"])
        except Exception:
            continue
        rows.append((cd, r.get("lineage") or "Unknown", [m for m in r["mutations"].split(";") if m]))
    all_dates = [d for d, _, _ in rows]
    out = {"design": {"origins": [o.isoformat() for o in ORIGINS], "window_days": WIN, "horizon_days": FUT,
                      "characteristic_threshold": CHAR_THRESHOLD, "min_lineage_sequences": MIN_SEQS,
                      "min_characteristic_mutations": MIN_CHAR_MUTS,
                      "availability": "collection dates only (this export has no date_submitted) - optimistic "
                                      "for the baselines, hence conservative for the model",
                      "data": {"n_sequences": len(rows), "min_date": min(all_dates).isoformat(),
                               "max_date": max(all_dates).isoformat()}},
           "per_origin": [], }

    # lineage -> characteristic mutation sets, computed ONCE on the pre-origin corpus of each origin
    for od in ORIGINS:
        cur = [r for r in rows if od - timedelta(days=WIN) <= r[0] < od]
        prv = [r for r in rows if od - timedelta(days=2 * WIN) <= r[0] < od - timedelta(days=WIN)]
        fut = [r for r in rows if od < r[0] <= od + timedelta(days=FUT)]
        if min(len(cur), len(fut)) < 200:
            continue
        lin_cur, lin_prv, lin_fut = Counter(), Counter(), Counter()
        muts_of = defaultdict(Counter)
        for _, lin, ms in cur:
            lin_cur[lin] += 1
            for m in ms:
                muts_of[lin][m] += 1
        for _, lin, _ms in prv:
            lin_prv[lin] += 1
        for _, lin, _ms in fut:
            lin_fut[lin] += 1
        ncur, nprv, nfut = sum(lin_cur.values()), sum(lin_prv.values()), sum(lin_fut.values())
        universe = [l for l, n in lin_cur.items()
                    if n / ncur >= MIN_LIN_FREQ and n >= MIN_SEQS and l != "Unknown"]
        universe = sorted(universe, key=lambda l: -lin_cur[l])[:20]
        recs = []
        for l in universe:
            char = [m for m, c in muts_of[l].items() if c / lin_cur[l] >= CHAR_THRESHOLD and m in sc]
            if len(char) < MIN_CHAR_MUTS:
                continue
            recs.append({"lineage": l,
                         "model_dapt": float(np.mean([float(sc[m]["dapt_pllr"]) for m in char])),
                         "model_v3comp": float(np.mean([comp(sc[m]) for m in char])),
                         "n_char": len(char),
                         "freq_cur": lin_cur[l] / ncur,
                         "freq_prv": lin_prv.get(l, 0) / nprv if nprv else 0.0,
                         "freq_fut": lin_fut.get(l, 0) / nfut})
        if len(recs) < 5:
            continue
        f_cur = np.array([r["freq_cur"] for r in recs])
        f_prv = np.array([r["freq_prv"] for r in recs])
        f_fut = np.array([r["freq_fut"] for r in recs])
        # growth forecaster in logit space (clipped), renormalised over the universe
        s_cur = (f_cur * len(recs) + 0.5) / (len(recs) + 0.5 * len(recs))
        s_prv = (f_prv * len(recs) + 0.5) / (len(recs) + 0.5 * len(recs))
        g = np.array([1 / (1 + np.exp(-(logit(s_cur[i]) + float(np.clip(logit(s_cur[i]) - logit(s_prv[i]), -2, 2)))))
                      for i in range(len(recs))])
        g = g / g.sum()
        top_real = set(np.argsort(-f_fut)[:5])
        jac = lambda idx: len(set(idx) & top_real) / max(len(set(idx) | top_real), 1)
        order_d = list(np.argsort(-np.array([r["model_dapt"] for r in recs])))
        order_c = list(np.argsort(-np.array([r["model_v3comp"] for r in recs])))
        order_cur = list(np.argsort(-f_cur))
        order_g = list(np.argsort(-g))
        out["per_origin"].append({
            "origin": od.isoformat(), "n_universe": len(recs),
            "n_cur": len(cur), "n_fut": len(fut),
            "model_dapt": {"rho": round(rho([r["model_dapt"] for r in recs], f_fut), 4),
                           "top5_jaccard": round(jac(order_d[:5]), 4), "top1_hit": int(order_d[0] == order_cur[0])},
            "model_v3composite": {"rho": round(rho([r["model_v3comp"] for r in recs], f_fut), 4),
                                  "top5_jaccard": round(jac(order_c[:5]), 4), "top1_hit": int(order_c[0] == order_cur[0])},
            "carry_forward": {"rho": round(rho(f_cur, f_fut), 4), "mae": round(float(np.mean(np.abs(f_cur - f_fut))), 4),
                              "top5_jaccard": round(jac(order_cur[:5]), 4),
                              "top1_hit": int(order_cur[0] == int(np.argmax(f_fut)))},
            "growth": {"rho": round(rho(g, f_fut), 4), "mae": round(float(np.mean(np.abs(g - f_fut))), 4),
                       "top5_jaccard": round(jac(order_g[:5]), 4)},
            "top_real_lineages": [recs[i]["lineage"] for i in np.argsort(-f_fut)[:5]],
            "top_model_lineages": [recs[i]["lineage"] for i in order_d[:5]],
        })

    agg = {}
    for name in ("model_dapt", "model_v3composite", "carry_forward", "growth"):
        vals = [r[name]["rho"] for r in out["per_origin"]]
        js = [r[name]["top5_jaccard"] for r in out["per_origin"]]
        if vals:
            agg[name] = {"rho_mean": round(float(np.mean(vals)), 4), "rho_min": round(float(np.min(vals)), 4),
                         "rho_max": round(float(np.max(vals)), 4),
                         "top5_jaccard_mean": round(float(np.mean(js)), 4)}
    out["summary"] = agg
    (HERE / "g34_d3_lineage_score.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
    print('origins:', [ (r['origin'], r['n_universe'], r['n_cur'], r['n_fut']) for r in out['per_origin']])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
