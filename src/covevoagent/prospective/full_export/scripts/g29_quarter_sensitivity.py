#!/usr/bin/env python
"""Full-depth prospective leg - quarter-balanced sensitivity (data-in-hand item B4).

The full-depth window (2025-07-10 -> 2026-09-01, 131,381 sequences) is month-unbalanced
(2025-09 -> 2026-01 alone is ~56% of it) and its last ~2 months are right-censored by submission
lag. This script re-computes the frozen-candidate metrics per collection quarter so the headline
number can be read against its own imbalance.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

LEG = paths.output_dir() / "prospective/prospective_leg"
HERE = LEG / "full_export"
MANIFEST = HERE / "g16/batch_manifest.tsv"
PAYLOAD = LEG / "prereg_v2/frozen_predictions_v2.json"
TOPKS = (10, 20, 50)
QUARTERS = [("2025Q3", "2025-07-10", "2025-09-30"), ("2025Q4", "2025-10-01", "2025-12-31"),
            ("2026Q1", "2026-01-01", "2026-03-31"), ("2026Q2", "2026-04-01", "2026-06-30"),
            ("2026Q3", "2026-07-01", "2026-09-01")]


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def main() -> int:
    payload = json.loads(PAYLOAD.read_text())
    muts = payload["candidate_universe"]["stratum_a_cohort"]["mutations"]
    names = [m["mutation"] for m in muts]
    scores = {
        "dapt_pllr": np.array([m["dapt_pllr"] for m in muts], float),
        "v3_composite": np.array([m["v3_composite"] for m in muts], float),
        "v3_fitness": np.array([m["v3_fitness"] for m in muts], float),
        "baseline_last_train_freq": np.array([m["baseline_last_train_freq"] for m in muts], float),
        "baseline_train_max_freq": np.array([m["baseline_train_max_freq"] for m in muts], float),
    }
    rows = [r for r in csv.DictReader(open(MANIFEST), delimiter="\t") if r.get("collection_date")]
    out = {"candidates": len(names), "quarters": {}}
    for q, lo, hi in QUARTERS:
        sel = [r for r in rows if lo <= r["collection_date"] <= hi]
        if len(sel) < 200:
            out["quarters"][q] = {"n_sequences": len(sel), "skipped": "fewer than 200 sequences"}
            continue
        c = Counter()
        for r in sel:
            for m in filter(None, r["mutations"].split(";")):
                c[m] += 1
        n = len(sel)
        freq = np.array([c.get(m, 0) / n for m in names])
        hit = freq >= 0.01
        entry = {"n_sequences": n, "n_mutations_observed": len(c),
                 "hit_rate_ge_1pct": round(float(hit.mean()), 4),
                 "n_hits": int(hit.sum()),
                 "carry_forward_from_previous_quarter": None, "rankings": {}}
        for k, s in scores.items():
            order = list(np.argsort(-s, kind="stable"))
            entry["rankings"][k] = {
                "spearman": round(rho(s, freq), 4),
                **{f"p@{kk}": round(float(hit[order[:kk]].mean()), 4) for kk in TOPKS},
            }
        out["quarters"][q] = entry
        # carry-forward: previous quarter's frequency as the predictor of this quarter
        prev_idx = [i for i, (qq, _, _) in enumerate(QUARTERS) if qq == q][0] - 1
        if prev_idx >= 0:
            p_lo, p_hi = QUARTERS[prev_idx][1], QUARTERS[prev_idx][2]
            psel = [r for r in rows if p_lo <= r["collection_date"] <= p_hi]
            pc = Counter()
            for r in psel:
                for m in filter(None, r["mutations"].split(";")):
                    pc[m] += 1
            pf = np.array([pc.get(m, 0) / max(len(psel), 1) for m in names])
            order = list(np.argsort(-pf, kind="stable"))
            entry["carry_forward_from_previous_quarter"] = {
                "predictor": QUARTERS[prev_idx][0], "spearman": round(rho(pf, freq), 4),
                **{f"p@{kk}": round(float(hit[order[:kk]].mean()), 4) for kk in TOPKS}}
    spread = {k: [out["quarters"][q]["rankings"][k]["spearman"] for q, _, _ in QUARTERS
                  if "rankings" in out["quarters"][q]] for k in scores}
    out["spearman_across_quarters"] = {k: {"values": v, "min": round(min(v), 4), "max": round(max(v), 4),
                                           "sign_stable": bool(all(x > 0 for x in v) or all(x < 0 for x in v))}
                                       for k, v in spread.items() if v}
    (HERE / "quarter_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"quarters": {q: {k: v for k, v in e.items() if k != "rankings"} for q, e in out["quarters"].items()},
                      "spearman_across_quarters": out["spearman_across_quarters"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
