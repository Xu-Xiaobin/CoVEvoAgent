#!/usr/bin/env python
"""Prospective leg step 4 — 2022-12-frozen predictions vs the 2025-07→2026-09 batch.

Candidates = the G11 train-era cohort (552 single mutations observed in GISAID up
to 2022-12, scored by the frozen v3/DAPT models — zero leakage by construction).
Outcome = frequency in the new batch (prospective window 2025-07-10 → 2026-09-01).
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

DEFAULT_LEG = paths.output_dir() / "prospective/full_export"
G11 = Path((str(paths.output_dir()) + '/fitness_forecast/fitness_forecast_merged.tsv'))

import argparse

LEG = G16 = None
WINDOW_START = "2025-07-10"
HIT_FREQ = 0.01


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg-dir", default=DEFAULT_LEG)
    ap.add_argument("--g16-dir", default=None, help="defaults to <leg-dir>/g16")
    ap.add_argument("--out-dir", default=None, help="defaults to <leg-dir>")
    ap.add_argument("--window-start", default=WINDOW_START)
    ap.add_argument("--hit-freq", type=float, default=HIT_FREQ)
    return ap.parse_args()


def main():
    global LEG, G16, WINDOW_START, HIT_FREQ
    a = parse_args()
    LEG = Path(a.leg_dir)
    G16 = Path(a.g16_dir) if a.g16_dir else LEG / "g16"
    OUT = Path(a.out_dir) if a.out_dir else LEG
    OUT.mkdir(parents=True, exist_ok=True)
    WINDOW_START, HIT_FREQ = a.window_start, a.hit_freq
    # ---- observed frequencies in the new batch ----
    rows = list(csv.DictReader(open(G16 / "batch_manifest.tsv"), delimiter="\t"))
    window = [r for r in rows if r["collection_date"] >= WINDOW_START]
    n_window, n_all = len(window), len(rows)
    mut_window, mut_all = Counter(), Counter()
    first_month = {}
    for r in rows:
        for m in filter(None, r["mutations"].split(";")):
            mut_all[m] += 1
            if r["collection_date"] >= WINDOW_START:
                mut_window[m] += 1
                mm = r["collection_date"][:7]
                if m not in first_month or mm < first_month[m]:
                    first_month[m] = mm

    # ---- frozen 2022-12 model scores (G11 cohort) ----
    g11 = {}
    for r in csv.DictReader(open(G11), delimiter="\t"):
        g11[r["mutation"]] = {
            "train_max_freq": float(r["train_max_freq"] or 0),
            "last_train_freq": float(r["last_train_freq"] or 0),
            "pred_fitness": float(r["pred_fitness"] or 0),
            "pred_fitness_plus_escape": float(r["pred_fitness_plus_escape"] or 0),
            "dapt_pllr": float(r["dapt_pllr"] or 0),
        }

    cands = list(g11)
    obs = np.array([mut_window.get(m, 0) / n_window for m in cands])
    hit = obs >= HIT_FREQ
    out = {"n_batch_sequences": n_all, "n_window_sequences": n_window,
           "n_candidates": len(cands), "n_candidates_hit": int(hit.sum()),
           "base_rate": float(hit.mean()),
           "n_mutations_observed_window": len(mut_window),
           "n_observed_not_in_candidates": len([m for m in mut_window if m not in g11])}

    # top-k precision for each ranking + baselines
    rankings = {"pred_fitness_plus_escape": "pred_fitness_plus_escape",
                "pred_fitness": "pred_fitness",
                "dapt_pllr": "dapt_pllr",
                "baseline_last_train_freq": "last_train_freq",
                "baseline_train_max_freq": "train_max_freq"}
    topk = {}
    for name, key in rankings.items():
        scores = np.array([g11[m][key] for m in cands])
        order = np.argsort(-scores)
        topk[name] = {f"p@{k}": float(hit[order[:k]].mean()) for k in (10, 20, 50, 100, 200)}
        topk[name]["spearman_vs_window_freq"] = float(spearmanr(scores, obs).statistic)
    out["topk"] = topk

    # novelty: window mutations absent from the frozen cohort
    novel = [(m, mut_window[m], mut_window[m] / n_window) for m in mut_window if m not in g11]
    novel.sort(key=lambda x: -x[1])
    out["novel_top"] = [{"mutation": m, "n": n, "freq": f} for m, n, f in novel[:15]]

    # dominant window mutations already in the cohort: model percentile + first month
    dom = [(m, mut_window[m]) for m in mut_window if m in g11]
    dom.sort(key=lambda x: -x[1])
    rank_pct = {}
    for name in ("pred_fitness_plus_escape", "dapt_pllr", "last_train_freq"):
        scores = np.array([g11[m][name] for m in cands])
        order = np.argsort(-scores)
        pos = {cands[idx]: r for r, idx in enumerate(order)}
        rank_pct[name] = {m: 1 - pos[m] / len(order) for m in cands}
    out["dominant_in_cohort"] = [{
        "mutation": m, "n_window": n, "freq_window": n / n_window,
        "first_month": first_month.get(m, ""),
        "pct_pred_fitness_plus_escape": round(rank_pct["pred_fitness_plus_escape"][m], 3),
        "pct_dapt_pllr": round(rank_pct["dapt_pllr"][m], 3),
        "pct_baseline_last_train_freq": round(rank_pct["last_train_freq"][m], 3),
    } for m, n in dom[:15]]

    # top-10 lists + novel mutation mass share
    top10 = {}
    keymap = {"pred_fitness_plus_escape": "pred_fitness_plus_escape",
              "dapt_pllr": "dapt_pllr",
              "baseline_last_train_freq": "last_train_freq"}
    for name in ("pred_fitness_plus_escape", "dapt_pllr", "baseline_last_train_freq"):
        scores = np.array([g11[m][keymap[name]] for m in cands])
        order = np.argsort(-scores)[:10]
        top10[name] = [{"mutation": cands[i], "score": round(float(scores[i]), 3),
                        "window_freq": round(float(obs[i]), 4),
                        "hit": bool(hit[i])} for i in order]
    out["top10_lists"] = top10
    n_pairs_cohort = sum(mut_window.get(m, 0) for m in g11)
    out["window_mutation_pairs_cohort"] = n_pairs_cohort
    out["window_mutation_pairs_novel"] = sum(v for m, v in mut_window.items() if m not in g11)
    (OUT / "prospective_metrics.json").write_text(json.dumps(out, indent=2))

    md = []
    md.append("# Prospective leg — 2026 GISAID batch vs the 2022-12 frozen models\n")
    md.append(f"- Batch (QC-passed, RBD-usable): **{n_all:,}** sequences; prospective window "
              f"(≥{WINDOW_START}) **{n_window:,}** sequences.\n")
    md.append(f"- Candidate universe: the G11 train-era cohort (**{len(cands)}** single mutations "
              f"observed up to 2022-12, scored by the frozen models — zero leakage).\n")
    md.append(f"- Outcome: window frequency ≥ {HIT_FREQ:.0%} → **{int(hit.sum())} hits** "
              f"(base rate {hit.mean():.1%}).\n")
    md.append("\n## Top-k precision (fraction of top-k that actually rose ≥1%)\n")
    md.append("| ranking | p@10 | p@20 | p@50 | p@100 | Spearman vs window freq |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for name in ("pred_fitness_plus_escape", "pred_fitness", "dapt_pllr",
                 "baseline_last_train_freq", "baseline_train_max_freq"):
        t = topk[name]
        md.append(f"| {name} | {t['p@10']:.2f} | {t['p@20']:.2f} | {t['p@50']:.2f} | "
                  f"{t['p@100']:.2f} | {t['spearman_vs_window_freq']:.3f} |")
    md.append("\n## What the rankings flag (top-10)\n")
    for name in ("pred_fitness_plus_escape", "dapt_pllr", "baseline_last_train_freq"):
        md.append(f"**{name}**: " + ", ".join(
            f"{d['mutation']}({d['window_freq']:.1%}{'✓' if d['hit'] else ''})"
            for d in top10[name]) + "\n")
    md.append("\n## Novelty (mutations absent from the 2022 candidate universe)\n")
    md.append(f"- observed window mutations: {len(mut_window)}; not in cohort: "
              f"**{out['n_observed_not_in_candidates']}**\n")
    md.append(f"- mutation-sequence pairs: cohort {n_pairs_cohort:,} vs novel "
              f"{out['window_mutation_pairs_novel']:,} "
              f"({out['window_mutation_pairs_novel']/max(1,n_pairs_cohort+out['window_mutation_pairs_novel']):.1%} novel)\n")
    md.append("- top novel: " + ", ".join(f"{m} ({f:.0%})" for m, n, f in novel[:10]) + "\n")
    md.append("\n## Dominant window mutations that ARE in the cohort (model percentile)\n")
    md.append("| mutation | window freq | first month | pct(v3 composite) | pct(DAPT PLLR) | pct(prevalence) |")
    md.append("|---|---:|---|---:|---:|---:|")
    for d in out["dominant_in_cohort"][:12]:
        md.append(f"| {d['mutation']} | {d['freq_window']:.1%} | {d['first_month']} | "
                  f"{d['pct_pred_fitness_plus_escape']:.2f} | {d['pct_dapt_pllr']:.2f} | "
                  f"{d['pct_baseline_last_train_freq']:.2f} |")
    (OUT / "prospective_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
