#!/usr/bin/env python
"""G28 - fitness extrapolation to future genotypes (the CoVFit endpoint).

Question (report 17.5-P-B / goal 4.19): can the frozen models *evaluate* a genotype that
appeared only after they were frozen? Candidate set = RBD substitutions observed inside the
prospective window (2025-07-10 .. 2026-09-01) of the 2026 GISAID batch; scores are the frozen
2022-12 models (raw/DAPT PLLR + the three v3 heads, all read from one source, g16/scores.tsv);
the outcome is the mutation's realized frequency in that window (and its within-window growth).

Design constraints carried over from the sizing probe:
  * evaluation is BLOCK-LEVEL (phi >= 0.9 co-occurrence blocks), because the 192 window
    mutations collapse into a handful of co-occurring lineages; per-mutation statistics are
    reported but explicitly flagged as pseudo-replicated;
  * for the novel stratum no pre-window prevalence baseline exists (all zeros by construction),
    which is exactly why this endpoint is informative - the within-window carry-forward
    baseline (first half -> outcome) is nevertheless reported as the honest comparator.

Claim boundary (pre-declared): this is a RETROSPECTIVE scoring audit. Candidates are selected
by having been observed in the same window that supplies the outcome, so it tests "given that a
substitution appeared, does the frozen score rank how far it spread", NOT "did the model predict
that it would appear". Rung 4 (prospective) belongs to G27.

Run: python agent/prospective_leg/g28_future_genotype/g28_future_genotype.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

LEG = paths.output_dir() / "prospective/prospective_leg"
HERE = Path(__file__).resolve().parent
MANIFEST = LEG / "g16/batch_manifest.tsv"
SCORES = LEG / "g16/scores.tsv"
G11_MERGED = paths.output_dir() / "fitness_forecast/fitness_forecast_merged.tsv"
PREREG = LEG / "prereg_v2/frozen_predictions_v2.json"

WINDOW = ("2025-07-10", "2026-09-01")
HALF2 = "2026-01-01"
BLOCK_PHI = 0.9
N_BOOT = 2000
N_PERM = 10000
SEED = 20260914
HIGH = 0.10          # "high-frequency" threshold for the top-k read-out
MODELS = ["dapt_pllr", "v3_composite", "v3_binding", "v3_expression", "v3_escape", "raw_pllr"]


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def blocks_of(seq_muts, mutations, phi=BLOCK_PHI):
    idx = {m: i for i, m in enumerate(mutations)}
    M = np.zeros((len(seq_muts), len(mutations)), dtype=np.int8)
    for i, ms in enumerate(seq_muts):
        for m in ms:
            if m in idx:
                M[i, idx[m]] = 1
    C = np.corrcoef(M.astype(float), rowvar=False) if len(mutations) > 1 else np.ones((1, 1))
    parent = list(range(len(mutations)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(mutations)):
        for j in range(i + 1, len(mutations)):
            c = C[i, j] if np.ndim(C) else 1.0
            if np.isfinite(c) and c >= phi:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    g = defaultdict(list)
    for i, m in enumerate(mutations):
        g[find(i)].append(m)
    return sorted((sorted(v) for v in g.values()), key=lambda b: (-len(b), b[0]))


def block_bootstrap(scores, outcome, block_ids, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    by_block = defaultdict(list)
    for i, b in enumerate(block_ids):
        by_block[b].append(i)
    keys = sorted(by_block)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = [i for p in pick for i in by_block[keys[p]]]
        r = spearman(np.asarray(scores)[idx], np.asarray(outcome)[idx])
        if np.isfinite(r):
            out.append(r)
    if not out:
        return float("nan"), float("nan"), float("nan")
    a = np.asarray(out)
    return float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def block_permutation_p(bx, by, n_perm=N_PERM, seed=SEED):
    """two-sided permutation p for the block-level Spearman"""
    obs = spearman(bx, by)
    if not np.isfinite(obs):
        return float("nan")
    rng = np.random.default_rng(seed + 1)
    bx = np.asarray(bx, float)
    by = np.asarray(by, float)
    cnt = 0
    for _ in range(n_perm):
        r = spearman(rng.permutation(bx), by)
        if np.isfinite(r) and abs(r) >= abs(obs):
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def _increment(model_block, baseline_block, outcome_block, n_blocks, n_boot=N_BOOT, seed=SEED):
    """Paired block bootstrap of rho(model, outcome) - rho(baseline, outcome) at block level."""
    model_block = np.asarray(model_block, float)
    baseline_block = np.asarray(baseline_block, float)
    outcome_block = np.asarray(outcome_block, float)
    point = spearman(model_block, outcome_block) - spearman(baseline_block, outcome_block)
    rng = np.random.default_rng(seed + 2)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_blocks, n_blocks)
        m = spearman(model_block[idx], outcome_block[idx])
        b = spearman(baseline_block[idx], outcome_block[idx])
        if np.isfinite(m) and np.isfinite(b):
            d.append(m - b)
    if not d:
        return {"delta": round(float(point), 6), "ci95": [None, None]}
    a = np.asarray(d)
    return {"delta": round(float(point), 6),
            "bootstrap_mean": round(float(a.mean()), 6),
            "ci95": [round(float(np.percentile(a, 2.5)), 6), round(float(np.percentile(a, 97.5)), 6)],
            "significant_positive": bool(np.percentile(a, 2.5) > 0)}


def main() -> int:
    rows = [r for r in csv.DictReader(open(MANIFEST), delimiter="\t") if r.get("collection_date")]
    win = [r for r in rows if WINDOW[0] <= r["collection_date"] <= WINDOW[1]]
    n_win = len(win)
    seq_muts = [sorted(filter(None, r["mutations"].split(";"))) for r in win]
    counts = defaultdict(int)
    for ms in seq_muts:
        for m in ms:
            counts[m] += 1
    half1_seq = [sorted(filter(None, r["mutations"].split(";")))
                 for r in win if r["collection_date"] < HALF2]
    half2_seq = [sorted(filter(None, r["mutations"].split(";")))
                 for r in win if r["collection_date"] >= HALF2]
    n1, n2 = len(half1_seq), len(half2_seq)
    c1, c2 = defaultdict(int), defaultdict(int)
    for ms in half1_seq:
        for m in ms:
            c1[m] += 1
    for ms in half2_seq:
        for m in ms:
            c2[m] += 1

    # pre-window material inside the same batch (collection < window start): the only
    # non-overlapping prevalence baseline that exists for this candidate set
    pre_seq = [sorted(filter(None, r["mutations"].split(";")))
               for r in rows if r["collection_date"] < WINDOW[0]]
    n_pre = len(pre_seq)
    c_pre = defaultdict(int)
    for ms in pre_seq:
        for m in ms:
            c_pre[m] += 1

    sc = {r["mutation"]: r for r in csv.DictReader(open(SCORES), delimiter="\t")}
    g11 = {r["mutation"]: r for r in csv.DictReader(open(G11_MERGED), delimiter="\t")}
    zref = json.load(open(PREREG))["z_references"]

    def composite(s):
        return ((float(s["v3_ACE2_binding"]) - zref["ACE2_binding"]["mean"]) / zref["ACE2_binding"]["std"]
                + (float(s["v3_RBD_expression"]) - zref["RBD_expression"]["mean"]) / zref["RBD_expression"]["std"]
                + (float(s["v3_LY_CoV1404_escape"]) - zref["LY_CoV1404_escape"]["mean"]) / zref["LY_CoV1404_escape"]["std"])

    window_muts = sorted(counts)
    novel = [m for m in window_muts if m not in g11]
    cohort_obs = [m for m in window_muts if m in g11]

    sets = {"window_all": window_muts, "novel_no_2022_prior": novel, "cohort_observed": cohort_obs}
    result = {
        "analysis": "G28 - fitness extrapolation to future genotypes (CoVFit endpoint)",
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window": {"start": WINDOW[0], "end": WINDOW[1], "n_sequences": n_win,
                   "half1": {"start": WINDOW[0], "end": "2025-12-31", "n_sequences": n1},
                   "half2": {"start": HALF2, "end": WINDOW[1], "n_sequences": n2},
                   "pre_window": {"start": "2024-09-01", "end": "2025-07-09", "n_sequences": n_pre}},
        "score_source": str(SCORES),
        "claim_boundary": ("retrospective scoring audit; candidates are selected by having been observed in the "
                           "same window that supplies the outcome, so this is 'can the frozen model evaluate a "
                           "genotype that appeared later', not 'did it predict the appearance'. Rung 4 is G27."),
        "design": {"block_phi": BLOCK_PHI, "n_bootstrap": N_BOOT, "n_permutation": N_PERM, "seed": SEED,
                   "primary_metric": "block-level Spearman(block-mean score, block-mean outcome frequency)",
                   "high_frequency_threshold": HIGH},
        "sets": {},
    }

    for name, muts in sets.items():
        blocks = blocks_of(seq_muts, muts)
        blk_of = {}
        for bi, b in enumerate(blocks):
            for m in b:
                blk_of[m] = bi
        freq = np.array([counts[m] / n_win for m in muts])
        freq2 = np.array([c2[m] / n2 for m in muts])
        growth = np.array([c2[m] / n2 - c1[m] / n1 for m in muts])
        carry1 = np.array([c1[m] / n1 for m in muts])
        blk = [blk_of[m] for m in muts]
        entry = {"n_mutations": len(muts), "n_blocks": len(blocks),
                 "block_sizes_top5": [len(b) for b in blocks[:5]],
                 "outcome": {"freq_min": round(float(freq.min()), 6), "freq_median": round(float(np.median(freq)), 6),
                             "freq_max": round(float(freq.max()), 6),
                             "n_ge_0.10": int((freq >= HIGH).sum()), "n_lt_0.01": int((freq < 0.01).sum())},
                 "models": {}, "baselines": {}}

        # block means
        bidx = defaultdict(list)
        for i, b in enumerate(blk):
            bidx[b].append(i)
        keys = sorted(bidx)
        b_freq = np.array([freq[bidx[k]].mean() for k in keys])
        b_growth = np.array([growth[bidx[k]].mean() for k in keys])
        b_carry = np.array([carry1[bidx[k]].mean() for k in keys])
        pre = np.array([c_pre[m] / n_pre if n_pre else 0.0 for m in muts])
        b_pre = np.array([pre[bidx[k]].mean() for k in keys])
        b_freq2 = np.array([freq2[bidx[k]].mean() for k in keys])
        entry["block_level_outcome"] = {
            "carry_prewindow_rho_vs_freq": round(spearman(b_pre, b_freq), 6),
            "carry_prewindow_permutation_p": round(block_permutation_p(b_pre, b_freq), 6),
            "carry_within_window_rho_vs_freq_PARTLY_CIRCULAR": round(spearman(b_carry, b_freq), 6),
            "carry_within_window_rho_vs_growth": round(spearman(b_carry, b_growth), 6),
            "n_mutations_absent_prewindow": int((pre == 0).sum()),
            "note": ("carry_prewindow is non-overlapping and legitimate; carry_within_window uses the first half of the "
                     "outcome window itself, so it shares data with the whole-window outcome and is reported only for "
                     "the strictly-ordered half1 -> half2 endpoint below"),
            "F2_strictly_ordered_half1_to_half2": {
                "baseline_half1_rho_vs_half2": round(spearman(b_carry, b_freq2), 6),
                "baseline_half1_permutation_p": round(block_permutation_p(b_carry, b_freq2), 6),
            },
        }
        for model in MODELS:
            if not all(model in sc[m] for m in muts):
                continue
            s = np.array([float(sc[m][model]) for m in muts], float)
            if model == "dapt_pllr":
                pass
            s_block = np.array([s[bidx[k]].mean() for k in keys])
            boot_mean, lo, hi = block_bootstrap(s_block, b_freq, list(range(len(keys))))
            p_perm = block_permutation_p(s_block, b_freq)
            entry["models"][model] = {
                "block_spearman_vs_freq": round(spearman(s_block, b_freq), 6),
                "block_spearman_vs_freq_ci95": [round(lo, 6), round(hi, 6)],
                "block_permutation_p": round(p_perm, 6),
                "block_spearman_vs_growth": round(spearman(s_block, b_growth), 6),
                "per_mutation_spearman_vs_freq_FLAGGED": round(spearman(s, freq), 6),
                "top10_high_freq_fraction": (round(float(np.mean(
                    [freq[i] >= HIGH for i in np.argsort(-s)[:10]])), 6) if len(muts) >= 10 else None),
                "F2_block_spearman_vs_half2": round(spearman(s_block, b_freq2), 6),
                "F2_increment_over_half1": _increment(s_block, b_carry, b_freq2, len(keys)),
            }
            if model == "v3_composite":
                # composite stored? recompute from heads for transparency
                entry["models"][model]["note"] = "v3 composite = z(ACE2)+z(expression)+z(escape) with stratum-A z-references"
        # composite (explicitly computed, same z-references as the pre-registration)
        s_comp = np.array([composite(sc[m]) for m in muts], float)
        s_comp_block = np.array([s_comp[bidx[k]].mean() for k in keys])
        bm, lo, hi = block_bootstrap(s_comp_block, b_freq, list(range(len(keys))))
        entry["models"]["v3_composite"] = {
            "block_spearman_vs_freq": round(spearman(s_comp_block, b_freq), 6),
            "block_spearman_vs_freq_ci95": [round(lo, 6), round(hi, 6)],
            "block_permutation_p": round(block_permutation_p(s_comp_block, b_freq), 6),
            "block_spearman_vs_growth": round(spearman(s_comp_block, b_growth), 6),
            "per_mutation_spearman_vs_freq_FLAGGED": round(spearman(s_comp, freq), 6),
            "top10_high_freq_fraction": (round(float(np.mean([freq[i] >= HIGH for i in np.argsort(-s_comp)[:10]])), 6)
                                         if len(muts) >= 10 else None),
            "F2_block_spearman_vs_half2": round(spearman(s_comp_block, b_freq2), 6),
            "F2_increment_over_half1": _increment(s_comp_block, b_carry, b_freq2, len(keys)),
            "note": "z(ACE2)+z(expression)+z(escape) with stratum-A z-references",
        }
        # cohort-only prevalence baselines
        if name == "cohort_observed":
            for bname, col in (("baseline_last_train_freq", "last_train_freq"),
                               ("baseline_train_max_freq", "train_max_freq")):
                s = np.array([float(g11[m][col] or 0) for m in muts], float)
                s_block = np.array([s[bidx[k]].mean() for k in keys])
                entry["baselines"][bname] = {
                    "block_spearman_vs_freq": round(spearman(s_block, b_freq), 6),
                    "block_permutation_p": round(block_permutation_p(s_block, b_freq), 6),
                    "top10_high_freq_fraction": round(float(np.mean([freq[i] >= HIGH for i in np.argsort(-s)[:10]])), 6),
                }
        # what the biggest blocks look like
        entry["largest_blocks"] = [
            {"size": len(b), "mean_freq": round(float(np.mean([counts[m] / n_win for m in b])), 6),
             "mean_dapt_pllr": round(float(np.mean([float(sc[m]["dapt_pllr"]) for m in b])), 4),
             "examples": b[:6]}
            for b in blocks[:4]]
        result["sets"][name] = entry

    out_json = HERE / "g28_future_genotype.json"
    out_json.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: {"n": v["n_mutations"], "blocks": v["n_blocks"],
                          "dapt_block_rho": v["models"].get("dapt_pllr", {}).get("block_spearman_vs_freq"),
                          "dapt_p": v["models"].get("dapt_pllr", {}).get("block_permutation_p"),
                          "carry_prewindow_rho": v["block_level_outcome"]["carry_prewindow_rho_vs_freq"],
                          "F2_model_vs_half2": v["models"].get("dapt_pllr", {}).get("F2_block_spearman_vs_half2"),
                          "F2_half1_baseline": v["block_level_outcome"]["F2_strictly_ordered_half1_to_half2"]["baseline_half1_rho_vs_half2"],
                          "F2_increment": v["models"].get("dapt_pllr", {}).get("F2_increment_over_half1")}
                      for k, v in result["sets"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
