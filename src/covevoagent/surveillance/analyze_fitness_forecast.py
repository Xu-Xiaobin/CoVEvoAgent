#!/usr/bin/env python
"""G11 — Step C: forecast validation analysis.

Merges v3 predicted scores (mutation_scores.tsv) with natural frequency
trajectories (mutation_weekly_frequency.tsv) and tests whether predicted
fitness anticipates test-era frequency rise:

  - gain = test-era max weekly freq  -  train-era max weekly freq
  - Spearman: predicted fitness (binding/expression/escape/composite/PLLR) vs gain
  - Quartile expansion: share of top vs bottom predicted-fitness quartiles that
    rise above frequency thresholds (chi-square)

Outputs -> output/fitness_forecast/ (report md/json + figures)
"""
import argparse
import csv
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from covevoagent import paths

OUT_DIR = paths.output_dir() / "fitness_forecast"

TRAIN_END = "2022-12-31"
TEST_START = "2024-01-01"
TEST_END = "2025-12-31"
EPS = 1e-6

LOGGER = logging.getLogger("analyze_fitness_forecast")


def setup_logging():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        handlers=[logging.FileHandler(OUT_DIR / "analyze_fitness_forecast.log"),
                  logging.StreamHandler(sys.stdout)],
    )


def load_weekly() -> pd.DataFrame:
    df = pd.read_csv(OUT_DIR / "mutation_weekly_frequency.tsv", sep="\t", dtype=str)
    df["week"] = df["week"].astype(str)
    df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce")
    return df


def frequency_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mut, g in df.groupby("mutation"):
        train = g[g["week"] <= TRAIN_END]
        test = g[(g["week"] >= TEST_START) & (g["week"] <= TEST_END)]
        train_max = float(train["frequency"].max()) if len(train) else 0.0
        test_max = float(test["frequency"].max()) if len(test) else 0.0
        last_train = float(train.sort_values("week")["frequency"].iloc[-1]) if len(train) else 0.0
        rows.append({
            "mutation": mut,
            "train_max_freq": train_max,
            "last_train_freq": last_train,
            "test_max_freq": test_max,
            "n_test_weeks": int(len(test)),
            "gain": test_max - train_max,
            "gain_vs_last": test_max - last_train,
            "log_gain": math.log2((test_max + EPS) / (train_max + EPS)),
        })
    return pd.DataFrame(rows)


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expansion_threshold", type=float, default=0.01,
                        help="test-era max frequency marking 'expansion'")
    args = parser.parse_args()
    setup_logging()

    scores = pd.read_csv(OUT_DIR / "mutation_scores.tsv", sep="\t", dtype=str)
    scores["pred_raw"] = pd.to_numeric(scores["pred_raw"], errors="coerce")
    freq = frequency_features(load_weekly())
    LOGGER.info("mutations with weekly data: %d | with scores: %d",
                len(freq), scores["mutation"].nunique())

    wide = scores.pivot_table(index="mutation", columns="assay_name",
                              values="pred_raw", aggfunc="first").reset_index()
    for col in wide.columns[1:]:
        wide[col] = pd.to_numeric(wide[col], errors="coerce")
    pllr = scores.groupby("mutation")["dapt_pllr"].first().rename("dapt_pllr")
    pllr = pd.to_numeric(pllr, errors="coerce")
    wide = wide.merge(pllr, on="mutation")
    df = freq.merge(wide, on="mutation", how="inner")
    for col in ["ACE2_binding", "RBD_expression", "LY_CoV1404_escape", "dapt_pllr"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["pred_fitness"] = zscore(df["ACE2_binding"]) + zscore(df["RBD_expression"])
    df["pred_fitness_plus_escape"] = df["pred_fitness"] + zscore(df["LY_CoV1404_escape"])
    LOGGER.info("merged analysis table: %d mutations", len(df))
    df.to_csv(OUT_DIR / "fitness_forecast_merged.tsv", sep="\t", index=False)

    predictors = {
        "pred_fitness": "v3 binding+expression (z-sum)",
        "ACE2_binding": "v3 ACE2 binding prediction",
        "RBD_expression": "v3 RBD expression prediction",
        "LY_CoV1404_escape": "v3 LY-CoV1404 escape prediction",
        "pred_fitness_plus_escape": "v3 binding+expression+escape (z-sum)",
        "dapt_pllr": "DAPT PLLR (zero-shot)",
    }
    targets = {"gain": "gain (test_max - train_max)", "log_gain": "log2 gain ratio"}

    results = {}
    for tname, tlabel in targets.items():
        y = df[tname]
        for pname, plabel in predictors.items():
            x = df[pname]
            mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 10:
                continue
            rho, p = spearmanr(x[mask], y[mask])
            results.setdefault(tname, {})[pname] = {"spearman": float(rho), "p": float(p), "n": int(mask.sum())}
            LOGGER.info("Spearman(%s vs %s) = %.4f (p=%.3g, n=%d)", plabel, tlabel, rho, p, mask.sum())

    # --- forecast cohort: mutations rare in the train era (the real forecast question) ---
    df["rare_in_train"] = df["train_max_freq"] < 0.01
    rare = df[df["rare_in_train"]].copy()
    LOGGER.info("forecast cohort (train_max<1%%): %d of %d mutations",
                len(rare), len(df))
    if len(rare) >= 20:
        for tname in targets:
            y = rare[tname]
            for pname, plabel in predictors.items():
                x = pd.to_numeric(rare[pname], errors="coerce")
                mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
                if mask.sum() < 10:
                    continue
                rho, p = spearmanr(x[mask], y[mask])
                results.setdefault(f"forecast_cohort_{tname}", {})[pname] = {
                    "spearman": float(rho), "p": float(p), "n": int(mask.sum())}
                LOGGER.info("FORECAST-COHORT Spearman(%s vs %s) = %.4f (p=%.3g, n=%d)",
                            plabel, tname, rho, p, mask.sum())

    # quartile expansion analysis
    thr = args.expansion_threshold
    df["expanded"] = df["test_max_freq"] >= thr
    quartiles = {}
    if df["pred_fitness"].notna().sum() >= 8:
        q = pd.qcut(df["pred_fitness"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
        for label in ["Q1_low", "Q4_high"]:
            sub = df[q == label]
            n = len(sub)
            n_exp = int(sub["expanded"].sum())
            rate = n_exp / n if n else 0.0
            mean_gain = float(sub["gain"].mean())
            quartiles[label] = {"n": n, "n_expanded": n_exp, "expansion_rate": rate,
                                "mean_gain": mean_gain, "median_gain": float(sub["gain"].median())}
            LOGGER.info("quartile %s: n=%d expanded=%d (%.1f%%) mean_gain=%.4f",
                        label, n, n_exp, 100 * rate, mean_gain)
        q1 = df[q == "Q1_low"]["expanded"]
        q4 = df[q == "Q4_high"]["expanded"]
        if len(q1) and len(q4):
            tbl = np.array([[int(q1.sum()), len(q1) - int(q1.sum())],
                            [int(q4.sum()), len(q4) - int(q4.sum())]])
            chi2, pchi, _, _ = chi2_contingency(tbl)
            quartiles["chi2_q1_vs_q4"] = {"chi2": float(chi2), "p": float(pchi)}
            LOGGER.info("chi2 top-vs-bottom quartile expansion: chi2=%.2f p=%.4g", chi2, pchi)

    # figures
    make_figures(df)

    report = {
        "stage": "G11 fitness-forecast validation",
        "n_mutations": int(len(df)),
        "expansion_threshold": thr,
        "n_expanded_mutations": int(df["expanded"].sum()),
        "spearman": results,
        "quartiles": quartiles,
        "summary": "Predicted fitness from the v3 DMS SFT model vs real test-era frequency rise "
                   "of train-era RBD mutations",
    }
    with open(OUT_DIR / "fitness_forecast_report.json", "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    write_markdown(df, results, quartiles, thr)
    LOGGER.info("report saved")


def make_figures(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.scatter(df["pred_fitness"], df["gain"], s=18, alpha=0.7)
    ax.set_xlabel("predicted fitness (v3 binding+expression, z-sum)")
    ax.set_ylabel("gain (test_max - train_max frequency)")
    ax.set_title("Predicted fitness vs test-era frequency gain")
    ax = axes[1]
    for pname, color in [("ACE2_binding", "#1f77b4"), ("RBD_expression", "#2ca02c"),
                         ("LY_CoV1404_escape", "#d62728")]:
        m = df[pname].notna()
        if m.sum() >= 10:
            ax.scatter(df.loc[m, pname], df.loc[m, "gain"], s=14, alpha=0.6, label=pname)
    ax.set_xlabel("predicted score (v3)")
    ax.set_ylabel("gain")
    ax.legend(fontsize=7)
    ax.set_title("Per-assay predictions vs gain")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fitness_forecast_scatter.png")
    fig.savefig(OUT_DIR / "fitness_forecast_scatter.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    q = pd.qcut(df["pred_fitness"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    rates = [float((df[q == l]["expanded"]).mean()) for l in ["Q1_low", "Q2", "Q3", "Q4_high"]]
    ax.bar(["Q1 (low pred fitness)", "Q2", "Q3", "Q4 (high pred fitness)"], rates,
           color=["#d62728", "#ff9896", "#aec7e8", "#1f77b4"])
    ax.set_ylabel(f"expansion rate (test_max freq >= 1%)")
    ax.set_title("Expansion rate by predicted-fitness quartile")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fitness_forecast_quartiles.png")
    fig.savefig(OUT_DIR / "fitness_forecast_quartiles.pdf")
    plt.close(fig)

    # top/bottom predicted fitness trajectories
    wk = load_weekly()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, label, color in [(axes[0], "Q1_low", "#d62728"), (axes[1], "Q4_high", "#1f77b4")]:
        q = pd.qcut(df["pred_fitness"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
        muts = df[q == label]["mutation"].tolist()
        sub = wk[wk["mutation"].isin(muts)]
        for mut, g in sub.groupby("mutation"):
            g = g.sort_values("week")
            ax.plot(g["week"], g["frequency"], lw=0.5, alpha=0.5, color=color)
        ax.set_title(f"{label} predicted fitness: frequency trajectories")
        ax.set_xlabel("week")
        ax.set_ylabel("frequency")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fitness_forecast_trajectories.png")
    fig.savefig(OUT_DIR / "fitness_forecast_trajectories.pdf")
    plt.close(fig)
    LOGGER.info("figures saved")


def write_markdown(df, results, quartiles, thr):
    lines = [
        "# G11 — Fitness-Forecast Validation Report", "",
        f"Date: 2026-08-04 | mutations scored+tracked: **{len(df)}** | expansion threshold: {thr:.0%}", "",
        "## Protocol", "",
        "1. Train-era (≤2022-12-31) RBD single substitutions observed in natural sequences (positions 331-531, DMS-covered).",
        "2. Each mutation scored with the **v3 DMS SFT model** (Wuhan-Hu-1 target): ACE2 binding, RBD expression, LY-CoV1404 escape + composite fitness = z(binding)+z(expression); DAPT PLLR as zero-shot baseline.",
        "3. Frequency trajectory from weekly RBD-sequence counts (train 968k / time_val 1.17M / test 0.52M samples).",
        f"4. gain = test-era max frequency (≥{TEST_START}) − train-era max frequency (≤{TRAIN_END}).", "",
        "## Spearman (predicted fitness vs frequency gain)", "",
        "| Predictor | gain | log2-gain ratio |",
        "|---|---|---|",
    ]
    for pname, plabel in [("pred_fitness", "v3 fitness (bind+expr)"), ("ACE2_binding", "v3 binding"),
                          ("RBD_expression", "v3 expression"), ("LY_CoV1404_escape", "v3 escape"),
                          ("pred_fitness_plus_escape", "v3 fitness+escape"),
                          ("dapt_pllr", "DAPT PLLR")]:
        g = results.get("gain", {}).get(pname, {})
        lg = results.get("log_gain", {}).get(pname, {})
        gs = f"{g['spearman']:.3f} (p={g['p']:.3g})" if g else "—"
        ls = f"{lg['spearman']:.3f} (p={lg['p']:.3g})" if lg else "—"
        lines.append(f"| {plabel} | {gs} | {ls} |")
    lines += ["", "## Forecast cohort (mutations rare in train era, train_max < 1%)", "",
              "| Predictor | gain Spearman | log2-gain Spearman |", "|---|---|---|"]
    for pname, plabel in [("pred_fitness", "v3 fitness (bind+expr)"), ("ACE2_binding", "v3 binding"),
                          ("RBD_expression", "v3 expression"), ("LY_CoV1404_escape", "v3 escape"),
                          ("pred_fitness_plus_escape", "v3 fitness+escape"), ("dapt_pllr", "DAPT PLLR")]:
        g = results.get("forecast_cohort_gain", {}).get(pname, {})
        lg = results.get("forecast_cohort_log_gain", {}).get(pname, {})
        gs = f"{g['spearman']:.3f} (p={g['p']:.3g})" if g else "—"
        ls = f"{lg['spearman']:.3f} (p={lg['p']:.3g})" if lg else "—"
        lines.append(f"| {plabel} | {gs} | {ls} |")
    lines += ["", "## Quartile expansion (by predicted fitness)", "",
              "| Quartile | n | expanded (≥1%) | rate | mean gain |", "|---|---|---|---|---|"]
    for label in ["Q1_low", "Q4_high"]:
        q = quartiles.get(label, {})
        if q:
            lines.append(f"| {label} | {q['n']} | {q['n_expanded']} | {q['expansion_rate']:.1%} | {q['mean_gain']:.4f} |")
    if "chi2_q1_vs_q4" in quartiles:
        c = quartiles["chi2_q1_vs_q4"]
        lines.append(f"\nTop vs bottom quartile expansion: chi2={c['chi2']:.2f}, p={c['p']:.4g}")
    lines += ["", "## Top-10 mutations by predicted fitness (with real gains)", "",
              "| mutation | pred fitness | binding | expression | escape | train max | test max | gain |",
              "|---|---|---|---|---|---|---|---|"]
    top = df.sort_values("pred_fitness", ascending=False).head(10)
    for _, r in top.iterrows():
        lines.append(f"| {r['mutation']} | {r['pred_fitness']:.2f} | {r.get('ACE2_binding', float('nan')):.3f} | "
                     f"{r.get('RBD_expression', float('nan')):.3f} | {r.get('LY_CoV1404_escape', float('nan')):.3f} | "
                     f"{r['train_max_freq']:.3f} | {r['test_max_freq']:.3f} | {r['gain']:+.3f} |")
    lines += ["", "## Caveats", "",
              "- Frequencies from the DAPT sample (train 1M balanced, val/test full windows) — noise for rare mutations.",
              "- Scores use Wuhan-Hu-1 background; natural background varies (Omicron etc.).",
              "- Test-window frequencies stop at the last available week (2025-07)."]
    Path(OUT_DIR / "fitness_forecast_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
