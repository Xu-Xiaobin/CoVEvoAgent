#!/usr/bin/env python
"""Acceptance part 2 — block bootstrap for the full-depth rank correlations, plus the
thin-vs-full comparison and two identity checks.

Why: on the full window DAPT PLLR's Spearman (0.270) exceeds the prevalence baseline's
(0.122) — the opposite of the first pass (0.209 vs 0.202) — while top-k precision still
favours prevalence. A per-mutation CI would be pseudo-replicated (G28/G30 lesson), so the
resampling unit is the phi >= 0.9 co-occurrence block computed from this batch itself.
"""
import csv, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

FE = paths.output_dir() / "prospective/full_export"
MANIFEST = FE / "g16" / "batch_manifest.tsv"
FIRST = Path((str(paths.output_dir() / "prospective") + '/prospective_metrics.json'))
G11 = Path((str(paths.output_dir()) + '/fitness_forecast/fitness_forecast_merged.tsv'))
OUT = FE / "acceptance"
WINDOW_START, HIT, PHI = "2025-07-10", 0.01, 0.9
SEED, B = 20260914, 2000
RANK = {"pred_fitness_plus_escape": "pred_fitness_plus_escape", "pred_fitness": "pred_fitness",
        "dapt_pllr": "dapt_pllr", "baseline_last_train_freq": "last_train_freq",
        "baseline_train_max_freq": "train_max_freq"}


def blocks(cohort, rows):
    """phi >= PHI co-occurrence blocks over the window sequences (G28/G30 rule)."""
    idx = {m: i for i, m in enumerate(cohort)}
    X = np.zeros((len(rows), len(cohort)), dtype=np.float32)
    for r_i, r in enumerate(rows):
        for m in r["muts"]:
            j = idx.get(m)
            if j is not None:
                X[r_i, j] = 1.0
    C = X.T @ X
    n = X.shape[0]
    p = X.mean(axis=0)
    den = np.sqrt(np.outer(p * (1 - p), p * (1 - p)))
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = (C / n - np.outer(p, p)) / den
    phi = np.nan_to_num(phi, nan=0.0)
    parent = list(range(len(cohort)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(cohort)):
        for j in range(i + 1, len(cohort)):
            if phi[i, j] >= PHI:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    grp = defaultdict(list)
    for i in range(len(cohort)):
        grp[find(i)].append(i)
    return [sorted(v) for v in grp.values()], phi


def main():
    rows = []
    with open(MANIFEST) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["collection_date"] >= WINDOW_START:
                r["muts"] = [m for m in r["mutations"].split(";") if m]
                rows.append(r)
    g11 = {r["mutation"]: {k: float(r[k] or 0) for k in set(RANK.values())}
           for r in csv.DictReader(open(G11), delimiter="\t")}
    cands = list(g11)
    n = len(rows)
    counts = Counter(m for r in rows for m in r["muts"])
    obs = np.array([counts.get(m, 0) / n for m in cands])
    hit = obs >= HIT
    scores = {k: np.array([g11[m][k] for m in cands]) for k in RANK.values()}
    rho = {k: float(spearmanr(scores[k], obs).statistic) for k in RANK.values()}

    bl, phi = blocks(cands, rows)
    eff = sum(len(b) ** 2 for b in bl) / len(cands)
    rng = np.random.default_rng(SEED)
    boot = defaultdict(list)
    nbl = len(bl)
    for _ in range(B):
        pick = rng.integers(0, nbl, nbl)
        sel = np.concatenate([bl[i] for i in pick])
        o = obs[sel]
        rs = {k: float(spearmanr(scores[k][sel], o).statistic) for k in RANK.values()}
        for k, v in rs.items():
            boot[k].append(v)
        boot["delta_dapt_minus_prev"].append(rs["dapt_pllr"] - rs["last_train_freq"])
        boot["delta_v3_minus_prev"].append(rs["pred_fitness_plus_escape"] - rs["last_train_freq"])
    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    rep = {"n_sequences": n, "n_candidates": len(cands), "n_hits": int(hit.sum()),
           "n_blocks": nbl, "largest_block": max(len(b) for b in bl),
           "effective_n_kish": float(len(cands) ** 2 / sum(len(b) ** 2 for b in bl)),
           "mean_block_size": float(np.mean([len(b) for b in bl])),
           "rho": rho, "rho_ci": {k: ci(v) for k, v in boot.items() if k in RANK},
           "delta_dapt_minus_prevalence": {"point": rho["dapt_pllr"] - rho["last_train_freq"],
                                           "ci": ci(boot["delta_dapt_minus_prev"])},
           "delta_v3_minus_prevalence": {"point": rho["pred_fitness_plus_escape"] - rho["last_train_freq"],
                                         "ci": ci(boot["delta_v3_minus_prev"])},
           "bootstrap": {"B": B, "seed": SEED, "unit": "phi>=0.9 co-occurrence blocks (this batch)"}}

    # identity checks
    pub_full = json.loads((FE / "prospective_metrics.json").read_text())
    pub_thin = json.loads(FIRST.read_text())
    rep["top10_identical_to_first_pass"] = {
        k: pub_full["top10_lists"][k] == pub_thin["top10_lists"][k] for k in pub_full["top10_lists"]}
    rep["top10_same_mutation_order"] = {
        k: [d["mutation"] for d in pub_full["top10_lists"][k]] ==
           [d["mutation"] for d in pub_thin["top10_lists"][k]] for k in pub_full["top10_lists"]}
    with open(FE / "g16" / "scores.tsv") as fh:
        scored = {r["mutation"] for r in csv.DictReader(fh, delimiter="\t")}
    rep["score_coverage"] = {"manifest_mutations": len(counts), "scored": len(scored),
                             "missing": len(set(counts) - scored), "extra": len(scored - set(counts))}

    # thin vs full table
    cmp = {"window_sequences": [pub_thin["n_window_sequences"], pub_full["n_window_sequences"]],
           "batch_sequences": [pub_thin["n_batch_sequences"], pub_full["n_batch_sequences"]],
           "mutations_observed": [pub_thin["n_mutations_observed_window"], pub_full["n_mutations_observed_window"]],
           "novel_mutations": [pub_thin["n_observed_not_in_candidates"], pub_full["n_observed_not_in_candidates"]],
           "hits": [pub_thin["n_candidates_hit"], pub_full["n_candidates_hit"]],
           "base_rate": [pub_thin["base_rate"], pub_full["base_rate"]],
           "novel_pair_share": [pub_thin["window_mutation_pairs_novel"] / (pub_thin["window_mutation_pairs_novel"] + pub_thin["window_mutation_pairs_cohort"]),
                                pub_full["window_mutation_pairs_novel"] / (pub_full["window_mutation_pairs_novel"] + pub_full["window_mutation_pairs_cohort"])]}
    for k in RANK:
        cmp[f"{k}_p@10"] = [pub_thin["topk"][k]["p@10"], pub_full["topk"][k]["p@10"]]
        cmp[f"{k}_p@20"] = [pub_thin["topk"][k]["p@20"], pub_full["topk"][k]["p@20"]]
        cmp[f"{k}_p@50"] = [pub_thin["topk"][k]["p@50"], pub_full["topk"][k]["p@50"]]
        cmp[f"{k}_spearman"] = [pub_thin["topk"][k]["spearman_vs_window_freq"], pub_full["topk"][k]["spearman_vs_window_freq"]]
    rep["thin_vs_full"] = cmp
    rep["first_pass_dir"] = str(FIRST)
    (OUT / "acceptance_blocks.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "thin_vs_full"}, indent=1))
    print("\nthin -> full (p@10 / p@20 / p@50 / rho):")
    for k in RANK:
        print(f"  {k:26s} {cmp[k+'_p@10'][0]:.2f}->{cmp[k+'_p@10'][1]:.2f}  "
              f"{cmp[k+'_p@20'][0]:.2f}->{cmp[k+'_p@20'][1]:.2f}  "
              f"{cmp[k+'_p@50'][0]:.2f}->{cmp[k+'_p@50'][1]:.2f}  "
              f"{cmp[k+'_spearman'][0]:.3f}->{cmp[k+'_spearman'][1]:.3f}")


if __name__ == "__main__":
    main()
