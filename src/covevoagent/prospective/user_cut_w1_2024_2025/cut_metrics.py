#!/usr/bin/env python
"""The user's exact walk-forward cut -- prediction *or* replay, measured (2026-09-16, log Phase 173).

The user proposed: "set 'now' to 2025-09, use the 2024-09 row 2025-09 data, predict what follows,
and validate on 2025-09 row 2026-09." Report S34.8 records that this is the design the project
already runs (G36 / S29) but that **this exact cut had not been run**, and that what is genuinely
open in it is the strength of the *one-year-stale* persistence baseline -- the recorded baselines
sit at the two extremes (a training-era snapshot at rho 0.1078 / p@10 0.90, and the immediately
preceding quarter at rho 0.72-0.78 / p@10 1.00).

This script runs that cut on the **corrected-label** corpus, with the frozen model side unchanged.

  observation window W1 = collection 2024-09-01 -> 2025-09-01   ("now" = 2025-09)
  outcome window     W2 = collection 2025-09-01 -> 2026-09-01   (validation)

Candidates, model scores and the outcome definition are byte-for-byte the published ones
(552-mutation G11 train-era cohort; hit = W2 frequency >= 1%); nothing is re-fitted, no threshold
moves, and the model side cannot move at all because the scores are read from the frozen table.

Baselines, all evaluated on the *same* W2 outcome:
  b_stale_year_g11_last  one-year-stale carry-forward: last weekly GISAID frequency <= 2025-09-01
                         (the G11 series ends 2025-07-07 -- 8 weeks short of the cut, stated)
  b_stale_year_g11_max   max weekly frequency inside W1
  b_adjacent_fresh       frequency in the 2025-07-10 -> 2025-08-31 stretch of the same corpus
                         (the freshest possible carry-forward on this cut; internal control)
  b_train_last/_max      training-era (<= 2022-12) snapshots, as in report S29

Self-check: the same code path is re-run on the full published window (2025-07-10 -> 2026-09-01)
and compared against the corrected reference numbers (report S32 / corrected_run); the report
records PASS or the exact disagreements.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom, spearmanr
from covevoagent import paths

ROOT = paths.repo_root()
MANIFEST = ROOT / "agent/prospective_leg/corrected_run/full_export/g16/batch_manifest.tsv"
G11_MERGED = ROOT / "esm_ft/esm_rbd_dapt/output/fitness_forecast/fitness_forecast_merged.tsv"
G11_WEEKLY = ROOT / "esm_ft/esm_rbd_dapt/output/fitness_forecast/mutation_weekly_frequency.tsv"
HIT_FREQ = 0.01
KS = (10, 20, 50, 100, 200)

# Corrected-label reference for the full published window (report S32 / corrected_run/out_metrics).
REFERENCE = {
    "n_window_sequences": 131381,
    "n_candidates": 552,
    "n_candidates_hit": 53,
    "base_rate": 0.09601449275362318,
    "n_mutations_observed_window": 554,
    "n_observed_not_in_candidates": 238,
    "p@10": {"dapt_pllr": 0.60, "pred_fitness_plus_escape": 0.30,
             "baseline_last_train_freq": 0.90, "baseline_train_max_freq": 0.50},
    "spearman": {"dapt_pllr": 0.2866931652628791, "pred_fitness_plus_escape": 0.16958166938422078,
                 "baseline_last_train_freq": 0.10784225515421808,
                 "baseline_train_max_freq": 0.25945318046985233},
}


def load_manifest(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append((r["collection_date"], tuple(m for m in r["mutations"].split(";") if m)))
    return rows


def window_counts(rows, lo, hi):
    """Per-mutation counts and sequence count for collection_date in [lo, hi] (inclusive)."""
    cnt, n = Counter(), 0
    for date, muts in rows:
        if lo <= date <= hi:
            n += 1
            cnt.update(muts)
    return cnt, n


def load_cohort():
    coh = {}
    with open(G11_MERGED) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            coh[r["mutation"]] = {
                "train_max_freq": float(r["train_max_freq"] or 0),
                "last_train_freq": float(r["last_train_freq"] or 0),
                "pred_fitness": float(r["pred_fitness"] or 0),
                "pred_fitness_plus_escape": float(r["pred_fitness_plus_escape"] or 0),
                "dapt_pllr": float(r["dapt_pllr"] or 0),
            }
    return coh


def load_weekly(lo, hi):
    """(last frequency <= hi, max frequency in [lo, hi]) per mutation, from the G11 weekly series."""
    last, mx = {}, {}
    with open(G11_WEEKLY) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m, wk, f = r["mutation"], r["week"], float(r["frequency"])
            if wk <= hi and (m not in last or wk > last[m][0]):
                last[m] = (wk, f)
            if lo <= wk <= hi:
                mx[m] = max(mx.get(m, 0.0), f)
    return last, mx


def auc(scores, hit):
    """Rank AUC of `scores` as a detector of `hit` (Mann-Whitney, ties get the average rank)."""
    pos, neg = scores[hit], scores[~hit]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="stable")
    ranks = np.empty(len(allv), dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(cands, scores, freq, hit, expansion, k_top=10):
    order = np.argsort(-scores, kind="stable")
    out = {f"p@{k}": float(hit[order[:k]].mean()) for k in KS if k <= len(cands)}
    out["spearman_vs_window_freq"] = float(spearmanr(scores, freq).statistic)
    out["auc_hit"] = auc(scores, hit)
    top = order[:k_top]
    out[f"mean_window_freq_top{k_top}"] = float(freq[top].mean())
    out[f"expansion_hits_in_top{k_top}"] = int(expansion[top].sum())
    out[f"p@{k_top}_expansion"] = float(expansion[top].mean())
    out["top10"] = [cands[i] for i in top]
    return out


def run_cut(rows, coh, cands, weekly_last, weekly_max, lo, hi,
            adjacent_lo=None, adjacent_hi=None, label=""):
    cnt, n_win = window_counts(rows, lo, hi)
    cnt_all, n_all = window_counts(rows, "0000-00-00", "9999-99-99")
    freq = np.array([cnt.get(m, 0) / n_win for m in cands])
    hit = freq >= HIT_FREQ
    scores = {k: np.array([coh[m][k] for m in cands])
              for k in ("dapt_pllr", "pred_fitness_plus_escape", "pred_fitness")}

    stale = np.array([weekly_last.get(m, ("", 0.0))[1] for m in cands])
    stale_max = np.array([weekly_max.get(m, 0.0) for m in cands])
    stale_weeks = [weekly_last.get(m, ("", 0))[0] for m in cands]

    res = {
        "label": label,
        "window": [lo, hi],
        "n_outcome_sequences": n_win,
        "n_batch_sequences": n_all,
        "n_candidates": len(cands),
        "n_candidates_hit": int(hit.sum()),
        "base_rate": float(hit.mean()),
        "n_mutations_observed_window": len(cnt),
        "n_observed_not_in_candidates": len([m for m in cnt if m not in coh]),
        "g11_stale_source_weeks": sorted(set(w for w in stale_weeks if w))[-3:],
        "rankings": {},
    }
    expansion = (stale < HIT_FREQ) & hit          # common under the stale baseline? no -> expansion
    res["n_expansion_candidates"] = int(expansion.sum())
    res["n_stale_common"] = int((stale >= HIT_FREQ).sum())

    for name, sc in scores.items():
        res["rankings"][name] = evaluate(cands, sc, freq, hit, expansion)
    res["rankings"]["baseline_stale_year_g11_last"] = evaluate(cands, stale, freq, hit, expansion)
    res["rankings"]["baseline_stale_year_g11_max"] = evaluate(cands, stale_max, freq, hit, expansion)
    res["rankings"]["baseline_last_train_freq"] = evaluate(
        cands, np.array([coh[m]["last_train_freq"] for m in cands]), freq, hit, expansion)
    res["rankings"]["baseline_train_max_freq"] = evaluate(
        cands, np.array([coh[m]["train_max_freq"] for m in cands]), freq, hit, expansion)
    if adjacent_lo is not None:
        cnt_adj, n_adj = window_counts(rows, adjacent_lo, adjacent_hi)
        fresh = np.array([cnt_adj.get(m, 0) / n_adj if n_adj else 0.0 for m in cands])
        res["adjacent_window"] = [adjacent_lo, adjacent_hi, n_adj]
        res["rankings"]["baseline_adjacent_fresh"] = evaluate(cands, fresh, freq, hit, expansion)
    # diagnostics: is the model a *different* signal, and does it rank the expansions high?
    def pct_rank(sc):
        order = np.argsort(-sc, kind="stable")
        pos = np.empty(len(order)); pos[order] = np.arange(len(order))
        return 1.0 - pos / len(order)

    diag = {}
    for a_name, a_sc in (("dapt_pllr", scores["dapt_pllr"]),
                         ("pred_fitness_plus_escape", scores["pred_fitness_plus_escape"])):
        diag[f"spearman_{a_name}_vs_stale_year"] = float(spearmanr(a_sc, stale).statistic)
        if adjacent_lo is not None:
            diag[f"spearman_{a_name}_vs_adjacent_fresh"] = float(
                spearmanr(a_sc, np.array(
                    [window_counts(rows, adjacent_lo, adjacent_hi)[0].get(m, 0) for m in cands]
                )).statistic)
        diag[f"mean_rank_percentile_of_expansions_{a_name}"] = float(
            pct_rank(a_sc)[expansion].mean()) if expansion.any() else None
    top_model = set(evaluate(cands, scores["dapt_pllr"], freq, hit, expansion)["top10"])
    top_stale = set(evaluate(cands, stale, freq, hit, expansion)["top10"])
    diag["model_top10_vs_stale_top10_overlap"] = len(top_model & top_stale)
    diag["model_top10_vs_stale_top10_shared"] = sorted(top_model & top_stale)
    res["diagnostics"] = diag
    res["expansion"] = expansion_report(cands, scores["dapt_pllr"], hit, expansion)
    res["hit_decomposition"] = {
        "n_hits": int(hit.sum()),
        "already_common_under_stale_baseline": int((hit & (stale >= HIT_FREQ)).sum()),
        "expansions": int(expansion.sum()),
    }
    res["novel_top"] = [{"mutation": m, "n": cnt[m], "freq": cnt[m] / n_win}
                        for m, _ in cnt.most_common() if m not in coh][:10]
    return res


def self_check(ref):
    problems = []
    if ref["n_outcome_sequences"] != REFERENCE["n_window_sequences"]:
        problems.append(f"n_window_sequences {ref['n_outcome_sequences']}")
    if ref["n_candidates_hit"] != REFERENCE["n_candidates_hit"]:
        problems.append(f"n_candidates_hit {ref['n_candidates_hit']}")
    if abs(ref["base_rate"] - REFERENCE["base_rate"]) > 1e-12:
        problems.append(f"base_rate {ref['base_rate']}")
    if ref["n_mutations_observed_window"] != REFERENCE["n_mutations_observed_window"]:
        problems.append(f"n_mutations_observed_window {ref['n_mutations_observed_window']}")
    if ref["n_observed_not_in_candidates"] != REFERENCE["n_observed_not_in_candidates"]:
        problems.append(f"n_observed_not_in_candidates {ref['n_observed_not_in_candidates']}")
    for name, want in REFERENCE["spearman"].items():
        got = ref["rankings"][name]["spearman_vs_window_freq"]
        if abs(got - want) > 5e-4:
            problems.append(f"rho[{name}] {got} != {want}")
    for name, want in REFERENCE["p@10"].items():
        got = ref["rankings"][name]["p@10"]
        if abs(got - want) > 1e-9:
            problems.append(f"p@10[{name}] {got} != {want}")
    return problems


BLOCKS_FILE = ROOT / "agent/prospective_leg/prereg_v3/frozen_predictions_v3.json"
BOOT_B = 2000
BOOT_SEED = 20260916
EXP_KS = (10, 20, 50)


def load_blocks():
    """phi >= 0.9 co-occurrence blocks (frozen with pre-registration v3), as mutation lists."""
    d = json.loads(BLOCKS_FILE.read_text())
    return d["blocks"]["blocks"], d["blocks"]["n_blocks"]


def expansion_report(cands, scores, hit, expansion):
    """Where the model has unique territory: the expansions (not common a year earlier, >=1% now).

    Baselines that rank by stale frequency cannot place an expansion anywhere near the top by
    construction, so this metric is reported as *enrichment over the expansion base rate*, with a
    hypergeometric tail probability, never as a head-to-head win.
    """
    order = np.argsort(-scores, kind="stable")
    n_exp, n_tot = int(expansion.sum()), len(cands)
    out = {"n_expansions": n_exp, "expansion_base_rate": n_exp / n_tot, "by_k": {}}
    for k in EXP_KS:
        got = int(expansion[order[:k]].sum())
        exp = k * n_exp / n_tot
        p = float(hypergeom.sf(got - 1, n_tot, n_exp, k)) if got > 0 else 1.0
        out["by_k"][f"top{k}"] = {
            "expansion_hits": got, "expected": round(exp, 3),
            "enrichment": round(got / exp, 2) if exp else None,
            "hypergeom_p": p,
            "names": [cands[i] for i in order[:k] if expansion[i]],
        }
    return out


def block_bootstrap_delta(cands, model, baselines, freq, hit, blocks, B=BOOT_B, seed=BOOT_SEED):
    """Paired block bootstrap of drho and dp@10 between the model and each baseline.

    Clusters = the frozen phi >= 0.9 blocks; candidates outside every block are singletons. Each
    draw resamples blocks with replacement, and both rankers are recomputed on the same draw
    (paired), so the interval is on the *difference*.
    """
    pos = {m: i for i, m in enumerate(cands)}
    clusters = [[pos[m] for m in blk if m in pos] for blk in blocks]
    covered = {i for cl in clusters for i in cl}
    clusters += [[i] for i in range(len(cands)) if i not in covered]
    clusters = [cl for cl in clusters if cl]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        pick = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([clusters[j] for j in pick])
        draws.append(idx)

    def stats(idx, sc):
        f, h = freq[idx], hit[idx]
        rho = float(spearmanr(sc[idx], f).statistic)
        order = np.argsort(-sc[idx], kind="stable")
        return rho, float(h[order[:10]].mean())

    out = {}
    for name, base in baselines.items():
        d_rho, d_p10, m_rho = [], [], []
        for idx in draws:
            r_m, p_m = stats(idx, model)
            r_b, p_b = stats(idx, base)
            d_rho.append(r_m - r_b)
            d_p10.append(p_m - p_b)
            m_rho.append(r_m)
        d_rho, d_p10 = np.array(d_rho), np.array(d_p10)
        out[name] = {
            "delta_rho_mean": float(d_rho.mean()),
            "delta_rho_ci95": [float(np.percentile(d_rho, 2.5)), float(np.percentile(d_rho, 97.5))],
            "frac_drho_le_0": float((d_rho <= 0).mean()),
            "delta_p10_mean": float(d_p10.mean()),
            "delta_p10_ci95": [float(np.percentile(d_p10, 2.5)), float(np.percentile(d_p10, 97.5))],
            "model_rho_ci95": [float(np.percentile(m_rho, 2.5)), float(np.percentile(m_rho, 97.5))],
        }
    return {"B": B, "seed": seed, "n_clusters": len(clusters), "deltas": out}


ORDER = ("dapt_pllr", "pred_fitness_plus_escape", "pred_fitness",
         "baseline_stale_year_g11_last", "baseline_stale_year_g11_max",
         "baseline_adjacent_fresh", "baseline_last_train_freq", "baseline_train_max_freq")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).with_name("user_cut_metrics.json")))
    ap.add_argument("--obs-start", default="2024-09-01")
    ap.add_argument("--obs-end", default="2025-09-01")
    ap.add_argument("--outcome-start", default="2025-09-01")
    ap.add_argument("--outcome-end", default="2026-09-01")
    a = ap.parse_args()

    rows = load_manifest(MANIFEST)
    coh = load_cohort()
    cands = sorted(coh)
    weekly_last, weekly_max = load_weekly(a.obs_start, a.obs_end)
    missing = [m for m in cands if m not in weekly_last]
    print(f"manifest rows {len(rows)} | candidates {len(cands)} | "
          f"candidates with no G11 weekly observation <= {a.obs_end}: {len(missing)}")

    full = run_cut(rows, coh, cands, weekly_last, weekly_max,
                   "2025-07-10", "2026-09-01", label="reference: full published window")
    problems = self_check(full)
    print("SELF-CHECK vs corrected reference:", "PASS" if not problems else f"FAIL {problems}")

    cut = run_cut(rows, coh, cands, weekly_last, weekly_max,
                  a.outcome_start, a.outcome_end,
                  adjacent_lo="2025-07-10", adjacent_hi="2025-08-31",
                  label="user cut: now = 2025-09; W1 2024-09..2025-09; W2 2025-09..2026-09")

    blocks, n_blocks = load_blocks()
    print(f"blocks: {n_blocks} frozen phi>=0.9 clusters")
    cnt_w2, n_w2 = window_counts(rows, a.outcome_start, a.outcome_end)
    cnt_adj, n_adj = window_counts(rows, "2025-07-10", "2025-08-31")
    freq_w2 = np.array([cnt_w2.get(m, 0) / n_w2 for m in cands])
    boot = block_bootstrap_delta(
        cands,
        np.array([coh[m]["dapt_pllr"] for m in cands]),
        {
            "stale_year_g11_last": np.array([weekly_last.get(m, ("", 0.0))[1] for m in cands]),
            "adjacent_fresh": np.array([cnt_adj.get(m, 0) / n_adj for m in cands]),
            "last_train_freq": np.array([coh[m]["last_train_freq"] for m in cands]),
        },
        freq_w2, freq_w2 >= HIT_FREQ, blocks)
    cut["block_bootstrap_delta_rho_model_minus_baseline"] = boot

    payload = {
        "generated_by": "agent/prospective_leg/user_cut_w1_2024_2025/cut_metrics.py",
        "phase": "log Phase 173 / report S37",
        "manifest": str(MANIFEST),
        "manifest_note": "corrected labels (report S31.1/S32); byte-identical to "
                         "prereg_v3/batch_manifest_corrected_full.tsv (md5 ba23d9263e7285...)",
        "cohort": str(G11_MERGED),
        "weekly_frequency_source": str(G11_WEEKLY),
        "hit_frequency": HIT_FREQ,
        "self_check": {"status": "PASS" if not problems else "FAIL", "problems": problems},
        "reference_full_window": full,
        "user_cut": cut,
    }
    Path(a.out).write_text(json.dumps(payload, indent=1))
    print(f"wrote {a.out}")

    r = cut["rankings"]
    print(f"\n=== user cut: W2 {a.outcome_start}..{a.outcome_end} "
          f"({cut['n_outcome_sequences']} sequences) | candidates {cut['n_candidates']} | "
          f"hits {cut['n_candidates_hit']} (base {cut['base_rate']:.4f}) | "
          f"expansions {cut['n_expansion_candidates']} | stale-common {cut['n_stale_common']} ===")
    print(f"{'ranker':38s} {'p@10':>6s} {'p@20':>6s} {'p@50':>6s} {'rho':>8s} {'AUC':>6s} "
          f"{'top10freq':>10s} {'exp@10':>7s}")
    for name in ORDER:
        if name not in r:
            continue
        d = r[name]
        print(f"{name:38s} {d['p@10']:6.2f} {d['p@20']:6.2f} {d['p@50']:6.2f} "
              f"{d['spearman_vs_window_freq']:8.4f} {d['auc_hit']:6.3f} "
              f"{d['mean_window_freq_top10']:10.4f} {d['expansion_hits_in_top10']:7d}")


if __name__ == "__main__":
    main()
