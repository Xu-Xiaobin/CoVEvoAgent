#!/usr/bin/env python
"""G21 — summary comparison table across baselines.

Merges per-baseline results (benchmark/results/*_baseline/) into one comparison
table against our CoVEvo model on the same dms_v3 position-holdout test set.
"""
import json
import sys
from pathlib import Path

import pandas as pd

BENCH = Path(__file__).resolve().parent
OUT = BENCH / "results"


def load_json(name):
    p = OUT / name
    return json.load(open(p)) if p.exists() else None


def main():
    ev = load_json("evescape_baseline/evescape_baseline_report.json")
    ml = load_json("mlaep_baseline/mlaep_baseline_report.json")
    e2 = load_json("e2vd_baseline/e2vd_escape_report.json") or {}

    rows = []
    # G20 three-stage rows (raw/DAPT PLLR + v3 SFT on the same v3 split)
    g20_path = BENCH / "results/g20_rows.tsv"
    if g20_path.exists():
        g20 = pd.read_csv(g20_path, sep="\t")
        for _, r in g20.iterrows():
            rows.append({"method": r["method"], "task": r["task"],
                         "pooled_spearman": r["pooled_spearman"],
                         "per_target_range": "—", "note": r["note"]})
    # EVEscape
    if ev:
        r = ev["results"].get("evescape", {})
        rows.append({
            "method": "EVEscape (unsupervised)",
            "task": "escape",
            "pooled_spearman": r.get("spearman"),
            "per_target_range": "n/a",
            "note": "precomputed official scores",
        })
        f = ev.get("forecast_emergence", {}).get("evescape", {})
        if f:
            rows.append({"method": "EVEscape", "task": "emergence (rare cohort)",
                         "pooled_spearman": f.get("rare_spearman"), "per_target_range": "-",
                         "note": "vs G11 frequency gain"})
    # MLAEP
    if ml:
        b = ml["results"].get("ACE2_binding", {})
        e = ml["results"].get("LY_CoV1404_escape", {})
        rows.append({"method": "MLAEP (supervised, direction-only)", "task": "binding",
                     "pooled_spearman": b.get("spearman"),
                     "per_target_range": "Wuhan -0.52**",
                     "note": "binary prob; reversed on Wuhan background"})
        rows.append({"method": "MLAEP", "task": "escape (8-Ab panel vs LY-CoV1404)",
                     "pooled_spearman": e.get("spearman_mean_panel"),
                     "per_target_range": "Wuhan 0.04 / BA.1 -0.06 / BA.2 0.04",
                     "note": "pooled inflated by cross-target baselines"})
    # E2VD (official reproduction, complete 2026-08-12: bind/escape/expr all done)
    # metrics are official AUC + Pearson corr on its own data/split (not Spearman on our split)
    e2vd_rows = [
        ("E2VD (supervised)", "binding (ACE2)", 0.870, "AUC 0.930 | official data/protocol"),
        ("E2VD (supervised)", "escape (multi-Ab panel)", 0.697, "AUC 0.871 | official data/protocol; not LY-CoV1404"),
        ("E2VD (supervised)", "expression (RBD)", 0.844, "AUC 0.925 | official data/protocol"),
    ]
    for method, task, corr, note in e2vd_rows:
        rows.append({"method": method, "task": task, "pooled_spearman": corr,
                     "per_target_range": "—", "note": note})
    # v3 reference — formal v3 = checkpoint-800 (rank-selected, G20/G21 use this)
    rows.append({"method": "v3 (ours, DMS SFT)", "task": "binding", "pooled_spearman": 0.690,
                 "per_target_range": "BA.1 0.72 / BA.2 0.67 / Wuhan 0.60", "note": "position-holdout test; ckpt-800"})
    rows.append({"method": "v3 (ours)", "task": "expression", "pooled_spearman": 0.738,
                 "per_target_range": "—", "note": "position-holdout test; ckpt-800"})
    rows.append({"method": "v3 (ours)", "task": "escape", "pooled_spearman": 0.454,
                 "per_target_range": "BA.1 0.24 / BA.2 0.02 / Wuhan -0.03",
                 "note": "within-target null — same artifact as MLAEP; Stage A' fixes to 0.31/0.12/0.12"})

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "g21_summary_table.tsv", sep="\t", index=False)
    print("\nsaved:", OUT / "g21_summary_table.tsv")


if __name__ == "__main__":
    main()
