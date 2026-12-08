#!/usr/bin/env python
"""R6: prevalence-only alerting baseline vs the full surveillance system (reviewer point 6).
Thresholds 0.05/0.1/0.5/1% weekly frequency; lead time vs JN.1 reaching 10% (2023-11-12);
alarm burden across the emergence cohort; plausibility-filter effect via DAPT-PLLR top decile."""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
JN1_MUTS = ["I332V", "L452W", "V445H", "N450D"]
JN1_DOMINANCE_WEEK = "2023-11-12"

def read_tsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def lead_weeks(first_week, dom_week):
    from datetime import date
    try:
        d1 = date.fromisoformat(first_week); d2 = date.fromisoformat(dom_week)
        return (d2 - d1).days / 7
    except ValueError:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekly", default=str(PROJECT/"output/fitness_forecast/mutation_weekly_frequency.tsv"))
    ap.add_argument("--merged", default=str(PROJECT/"output/fitness_forecast/fitness_forecast_merged.tsv"))
    ap.add_argument("--r7", default=str(PROJECT/"output/r7_demo/r7_deployment_report.json"))
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r6_prevalence_baseline.json"))
    args = ap.parse_args()
    thresholds = [0.0005, 0.001, 0.005, 0.01]

    weekly = read_tsv(args.weekly)
    by_mut = defaultdict(list)
    for r in weekly:
        by_mut[r["mutation"]].append((r["week"], float(r["frequency"])))
    for m in by_mut:
        by_mut[m].sort()

    def first_cross(mut, thr, after=None):
        for w, f in by_mut.get(mut, []):
            if after and w <= after:
                continue
            if f >= thr:
                return w
        return None

    merged = {r["mutation"]: r for r in read_tsv(args.merged)}
    dapt = [float(r["dapt_pllr"]) for r in merged.values() if str(r.get("dapt_pllr", "")).strip() not in {"", "nan"}]
    import numpy as np
    top_decile = float(np.quantile(dapt, 0.9)) if dapt else None

    rep = {"dominance_definition": "first week with >=10% weekly frequency (2023-11-12)",
           "thresholds": thresholds, "dapt_top_decile_threshold": round(top_decile, 4) if top_decile is not None else None,
           "jn1": {}, "alarm_burden": {}, "sensitivity": {}}
    for thr in thresholds:
        # JN.1 mutations
        for m in JN1_MUTS:
            w = first_cross(m, thr)
            lw = lead_weeks(w, JN1_DOMINANCE_WEEK) if w else None
            rep["jn1"][str(thr)] = rep["jn1"].get(str(thr), {})
            rep["jn1"][str(thr)][m] = {"first_cross": w, "lead_weeks": round(lw, 1) if lw is not None else None}
        # alarm burden: all cohort mutations crossing the threshold in 2023 (before dominance week)
        crossing = [m for m in by_mut if first_cross(m, thr, after="2022-12-31") is not None]
        before_dom = [m for m in crossing if (first_cross(m, thr, after="2022-12-31") or "") <= JN1_DOMINANCE_WEEK]
        plausible = [m for m in before_dom if merged.get(m) and
                     float(merged[m].get("dapt_pllr") or 0) >= (top_decile or 0)]
        rep["alarm_burden"][str(thr)] = {
            "n_cohort_crossed_in_2023": len(crossing),
            "n_alerts_before_jn1_dominance": len(before_dom),
            "n_after_dapt_plausibility_filter": len(plausible),
            "false_alert_rate_prev_only": round(len(before_dom) / max(1, len(before_dom)), 4),
            "filter_reduction": round(1 - len(plausible) / max(1, len(before_dom)), 4) if before_dom else None}
        # sensitivity: share of the 4 JN.1 mutations alerted before dominance
        hit = sum(1 for m in JN1_MUTS if (first_cross(m, thr) or "") <= JN1_DOMINANCE_WEEK)
        rep["sensitivity"][str(thr)] = {"jn1_hit_rate": hit / len(JN1_MUTS)}
    # system (r7) comparison
    r7 = json.load(open(args.r7))
    rep["system_r7"] = {"jn1_alerting": r7["jn1_alerting"][:4],
                        "aggregate": r7["aggregate_metrics"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("system_r7",)}, indent=1))
    print("written:", args.out)

if __name__ == "__main__":
    main()
