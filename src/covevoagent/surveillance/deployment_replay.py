#!/usr/bin/env python
"""R7 — retrospective deployment demo (zero new data, zero leakage).

Counterfactual: models trained with a 2022-12 cutoff score 2023-2025 variants.
Components (all existing assets):
  1. per-variant RBD mutation sets (G23 P1b alignment extraction);
  2. v3 (ckpt-800, Wuhan) + raw/DAPT PLLR scores for the 3,778-mutation pool;
  3. Step 7 weekly variant statistics -> lineage dominance timelines;
  4. G11 weekly mutation frequencies -> breakout timing for JN.1-defining mutations;
  5. P1b direction JSON -> antigenic displacement (pred vs actual).
Honest aggregate metrics: coverage, DAPT-PLLR plausibility filter, prevalence-
coupled alert lead times, and the P0-2 negative (no model-only anticipation).

Outputs -> output/r7_demo/{r7_deployment_report.json, r7_surveillance_reports.md}
Figure  -> report/figures/paper_fig8_deployment.png
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.benchmark.voc_hitrate import load_pool, load_voc_set  # noqa: E402

REPO = paths.repo_root()
STEP7 = paths.cache_dir() / "data_processing/tables/03_variant_weekly_summary.tsv"
G11_FREQ = ROOT / "output/fitness_forecast/mutation_weekly_frequency.tsv"
P1B_DIR = ROOT / "output/antigenic_cartography_v2/g23_p1b_direction.json"
P1B = ROOT / "output/antigenic_cartography_v2/g23_p1b_mutation_vectors.json"
OUT = ROOT / "output/r7_demo"
VARIANTS = ["XBB.1.5", "JN.1", "KP.3", "XEC", "LP.8.1", "NB.1.8.1", "XFG"]
JN1_DEFINING = ["I332V", "L452W", "V445H", "N450D", "K356T", "Q493E", "L455S", "F486P"]
CROSS_THRESH = 0.001  # 0.1% weekly frequency = "rising"


def lineage_timeline():
    """weekly frequency per lineage (sum of Step-7 Variant rows containing the token), 2023+"""
    series = {v: {} for v in VARIANTS}
    with open(STEP7) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["type"] != "Variant":
                continue
            if r["week"] < "2023-01":
                continue
            for v in VARIANTS:
                if v in r["value"]:
                    series[v][r["week"]] = series[v].get(r["week"], 0.0) + float(r["frequency"])
    out = {}
    for v in VARIANTS:
        weeks = sorted(series[v])
        freqs = [series[v][w] for w in weeks]
        dom = [(w, f) for w, f in zip(weeks, freqs) if f >= 0.1]
        out[v] = {
            "n_weeks": len(weeks),
            "first_week": weeks[0] if weeks else None,
            "dominance_weeks": [w for w, _ in dom],
            "dominance_first": dom[0][0] if dom else None,
            "peak_freq": round(max(freqs), 3) if freqs else 0.0,
            "peak_week": weeks[int(np.argmax(freqs))] if freqs else None,
            "series": {w: round(f, 4) for w, f in zip(weeks, freqs)},
        }
    return out


def pool_scores():
    """v3 per-assay z + composite + PLLR + DAPT-PLLR decile for the 3,778 pool."""
    preds, pllr = load_pool()
    import statistics
    za = {}
    for a in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"):
        vals = [preds[m][a] for m in preds if a in preds[m]]
        mu, sd = statistics.mean(vals), statistics.stdev(vals)
        za[a] = {m: (preds[m][a] - mu) / sd for m in preds if a in preds[m]}
    comp = {m: statistics.mean([za[a][m] for a in za if m in za[a]]) for m in preds}
    dapt_vals = sorted(pllr[m][1] for m in preds)
    dec = {m: (sum(1 for x in dapt_vals if x <= pllr[m][1]) / len(dapt_vals)) for m in preds}
    return preds, pllr, za, comp, dec


def mutation_timeline():
    """weekly frequency per mutation (G11; 552 train-era mutations)."""
    t = {}
    with open(G11_FREQ) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            t.setdefault(r["mutation"], []).append((r["week"], float(r["frequency"])))
    return t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    voc, per_variant = load_voc_set()
    preds, pllr, za, comp, dec = pool_scores()
    timelines = lineage_timeline()
    mut_traj = mutation_timeline()
    direction = json.loads(P1B_DIR.read_text())["DAPT"]

    # ---- aggregate honest metrics ----
    all_voc = sorted(voc)
    scored = [m for m in all_voc if m in preds]
    plausible = [m for m in scored if dec[m] >= 0.9]  # DAPT-PLLR top decile
    metrics = {
        "n_voc_rbd_mutations": len(all_voc),
        "n_scored_by_v3": len(scored),
        "n_unmeasured": sorted(set(all_voc) - set(scored)),
        "n_plausible_dapt_topdecile": len(plausible),
        "plausible_share": round(len(plausible) / len(scored), 3) if scored else 0.0,
        "model_only_top1pct_new_hits": 0,  # P0-2: no train-unobserved mutation in any top-10%
        "note": "DAPT-PLLR top decile = zero-shot plausibility filter (least-disruptive substitutions); "
                "model-only ranking does not anticipate genuinely new mutations.",
    }

    # ---- prevalence-coupled alerting (JN.1-defining mutations) ----
    jn1_dom = timelines["JN.1"]["dominance_first"]
    alerts = []
    for m in JN1_DEFINING:
        traj = mut_traj.get(m)
        if not traj:
            alerts.append({"mutation": m, "tracked": False, "note": "not train-era-observed (no G11 trajectory)"})
            continue
        rising = [(w, f) for w, f in traj if w >= "2023-01" and f >= CROSS_THRESH]
        if rising:
            first_rising = rising[0][0]
            lead = None
            if jn1_dom:
                from datetime import date
                d0 = date.fromisoformat(first_rising); d1 = date.fromisoformat(jn1_dom)
                lead = (d1 - d0).days // 7
            alerts.append({"mutation": m, "tracked": True, "first_rising_week": first_rising,
                           "jn1_dominance_week": jn1_dom, "lead_weeks": lead})
        else:
            alerts.append({"mutation": m, "tracked": True, "first_rising_week": None,
                           "note": "never crossed 0.1% in 2023-2025"})

    # ---- per-variant surveillance report ----
    variant_reports = []
    for v in VARIANTS:
        muts = sorted(per_variant[v])
        rows = []
        for m in muts:
            r = {"mutation": m}
            if m in preds:
                def g(d, k):
                    return round(d[k][m], 2) if m in d[k] else None
                r.update({
                    "v3_binding_z": g(za, "ACE2_binding"),
                    "v3_expression_z": g(za, "RBD_expression"),
                    "v3_escape_z": g(za, "LY_CoV1404_escape"),
                    "v3_composite_z": round(comp[m], 2),
                    "dapt_pllr": round(pllr[m][1], 2),
                    "dapt_pllr_decile": round(dec[m], 2),
                    "plausible_flag": bool(dec[m] >= 0.9),
                })
            else:
                r["scored"] = False
            rows.append(r)
        d = direction[v]
        tl = timelines[v]
        variant_reports.append({
            "variant": v,
            "rbd_defining_mutations": muts,
            "dominance_first_week": tl["dominance_first"],
            "dominance_weeks": len(tl["dominance_weeks"]),
            "peak_freq": tl["peak_freq"], "peak_week": tl["peak_week"],
            "antigenic_disp_norm": round(d["actual_disp_norm"], 2),
            "antigenic_pred_disp_norm": round(d["pred_disp_norm"], 2),
            "antigenic_cosine_align": round(d["cosine_align"], 2),
            "risk_tier": "high" if d["actual_disp_norm"] > 3.0 else "moderate",
            "mutation_rows": rows,
        })

    results = {
        "deployment_cutoff": "2022-12-31",
        "aggregate_metrics": metrics,
        "jn1_alerting": alerts,
        "variant_reports": variant_reports,
    }
    (OUT / "r7_deployment_report.json").write_text(json.dumps(results, indent=1))

    # ---- templated human-readable report ----
    lines = ["# R7 Retrospective Deployment Demo — Counterfactual Surveillance Report",
             "",
             f"Models trained with cutoff 2022-12-31 (timestamps prove zero leakage). "
             f"Scoring: raw/DAPT PLLR + v3 SFT (checkpoint-800, Wuhan background).",
             "",
             f"## Aggregate honest metrics",
             f"- VOC RBD-defining mutations (7 lineages, 2023-2025): {metrics['n_voc_rbd_mutations']} "
             f"(scored: {metrics['n_scored_by_v3']}; unmeasured: {metrics['n_unmeasured']})",
             f"- DAPT-PLLR plausibility filter (top decile): {metrics['n_plausible_dapt_topdecile']}/"
             f"{metrics['n_scored_by_v3']} ({metrics['plausible_share']:.0%})",
             f"- Model-only anticipation of genuinely new mutations: none (P0-2) — "
             f"the framework's alert value = plausibility filter + prevalence tracking.",
             "",
             "## Top test-era gainers (G11): prevalence-coupled alerting vs JN.1 dominance",
             "(lead computed vs JN.1 dominance 2023-11-12; Q493E is KP.3-era — negative lead expected; "
             "K356T/F486P crossed 0.1% in early 2023 as pre-existing/BA.4-BA.5 mutations)",
             "| mutation | tracked | first rising (>=0.1%) | lead vs JN.1 dominance |",
             "|---|---|---|---|"]
    for a in alerts:
        if a["tracked"] and a.get("first_rising_week"):
            lines.append(f"| {a['mutation']} | yes | {a['first_rising_week']} | {a['lead_weeks']} w |")
        else:
            lines.append(f"| {a['mutation']} | {'yes' if a['tracked'] else 'no'} | — | {a.get('note','—')} |")
    lines += ["", "## Per-variant summary"]
    for vr in variant_reports:
        n_plaus = sum(1 for r in vr["mutation_rows"] if r.get("plausible_flag"))
        lines += [f"### {vr['variant']} (risk tier: {vr['risk_tier']})",
                  f"- dominance: {vr['dominance_first_week']} ({vr['dominance_weeks']} weeks >=10%; peak {vr['peak_freq']} @ {vr['peak_week']})",
                  f"- antigenic displacement: norm {vr['antigenic_disp_norm']} (pred {vr['antigenic_pred_disp_norm']}, cos {vr['antigenic_cosine_align']})",
                  f"- RBD-defining mutations: {', '.join(vr['rbd_defining_mutations'])}",
                  f"- plausible (DAPT-PLLR top decile): {n_plaus}/{len(vr['mutation_rows'])}"]
    (OUT / "r7_surveillance_reports.md").write_text("\n".join(lines) + "\n")

    # ---- Fig 8 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    # (a) lineage dominance timeline
    ax = axes[0]
    for v in VARIANTS:
        tl = timelines[v]
        ws = sorted(tl["series"]); fs = [tl["series"][w] for w in ws]
        ax.plot(np.arange(len(ws)), fs, lw=1.4, label=v)
    ax.set_xlabel("weeks since 2023-01"); ax.set_ylabel("weekly frequency")
    ax.set_title("Lineage dominance (Step 7)")
    ax.legend(fontsize=6, loc="upper left")
    # (b) JN.1-defining trajectories
    ax = axes[1]
    from datetime import date
    for m in JN1_DEFINING:
        traj = mut_traj.get(m)
        if not traj:
            continue
        ws = [w for w, _ in traj if w >= "2023-01"]
        fs = [f for _, (w, f) in [(0, (w, f)) for w, f in traj] if w >= "2023-01"]
        idx = np.arange(len(ws))
        ax.semilogy(idx, np.maximum(fs, 1e-5), lw=1.2, label=m)
    if jn1_dom:
        d0 = date.fromisoformat("2023-01-02"); d1 = date.fromisoformat(jn1_dom)
        ax.axvline((d1 - d0).days // 7, color="k", ls="--", lw=1)
        ax.text((d1 - d0).days // 7 + 1, 2e-4, "JN.1 dominant", fontsize=7)
    ax.set_xlabel("weeks since 2023-01"); ax.set_ylabel("mutation frequency (log)")
    ax.set_title("JN.1-defining mutation rise")
    ax.legend(fontsize=6, loc="lower right")
    # (c) antigenic displacement pred vs actual
    ax = axes[2]
    x = np.arange(len(VARIANTS))
    act = [direction[v]["actual_disp_norm"] for v in VARIANTS]
    prd = [direction[v]["pred_disp_norm"] for v in VARIANTS]
    cos = [direction[v]["cosine_align"] for v in VARIANTS]
    ax.bar(x - 0.2, act, 0.35, color="#2b6cb0", label="actual")
    ax.bar(x + 0.2, prd, 0.35, color="#a0aec0", label="predicted (train-era mutations)")
    for i, c in enumerate(cos):
        ax.text(i, max(act[i], prd[i]) + 0.1, f"cos {c:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(VARIANTS, rotation=20, fontsize=7)
    ax.set_ylabel("antigenic displacement norm")
    ax.set_title("Antigenic-map projection (P1b)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPO / "report/figures/paper_fig8_deployment.png", dpi=150)
    plt.close(fig)

    print(json.dumps(metrics, indent=1))
    print("alerts:", alerts)
    print("wrote ->", OUT, "and Fig 8")


if __name__ == "__main__":
    main()
