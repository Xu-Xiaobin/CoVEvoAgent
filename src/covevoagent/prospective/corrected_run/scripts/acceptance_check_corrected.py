# CORRECTED-INPUT COPY of full_export/scripts/acceptance_check.py (input root redirected)
#!/usr/bin/env python
"""Acceptance check for the full-depth prospective leg (2026-09-14/15).

Independent recomputation from `g16/batch_manifest.tsv` — it does not import or reuse
`prospective_metrics_full.py`, so agreement between the two is real evidence rather
than a tautology. Then four sensitivity analyses for the two weaknesses flagged in the
data check (README §2):

  1. reproduce the published endpoint exactly (p@k, Spearman, hits, novelty share)
  2. QC-status filter: keep only Nextclade good+mediocre instead of all RBD-usable rows
  3. censoring: drop the under-ascertained tail (2026-07/08), and the strict high-volume core
  4. month-balanced endpoint: mean of monthly frequencies instead of pooled frequency
  5. strictly ordered W1 (2025-07-10→2025-12-31) → W2 (2026-01-01→2026-09-01),
     i.e. the full-depth counterpart of G30's persistence comparison

Writes `acceptance/acceptance.json` + `acceptance/ACCEPTANCE.md`.
"""
import csv, json, os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

FE = Path((str(paths.output_dir() / "prospective/corrected_run") + '/full_export'))
MANIFEST = FE / "g16" / "batch_manifest.tsv"
G11 = Path((str(paths.output_dir()) + '/fitness_forecast/fitness_forecast_merged.tsv'))
PUB = FE / "prospective_metrics.json"
OUT = FE / "acceptance"
WINDOW_START = "2025-07-10"
HIT = 0.01
RANKINGS = {"pred_fitness_plus_escape": "pred_fitness_plus_escape", "pred_fitness": "pred_fitness",
            "dapt_pllr": "dapt_pllr", "baseline_last_train_freq": "last_train_freq",
            "baseline_train_max_freq": "train_max_freq"}


def load_rows():
    with open(MANIFEST) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r["muts"] = [m for m in r["mutations"].split(";") if m]
            yield r


def freq_table(rows, keep=None):
    n = 0
    c = Counter()
    for r in rows:
        if keep and not keep(r):
            continue
        n += 1
        for m in r["muts"]:
            c[m] += 1
    return n, c


def endpoint(n, counts, cands, g11, hit=HIT, base=None):
    obs = np.array([counts.get(m, 0) / n for m in cands])
    h = obs >= hit
    out = {"n_sequences": n, "n_hits": int(h.sum()), "base_rate": float(h.mean())}
    for name, key in RANKINGS.items():
        s = np.array([g11[m][key] for m in cands])
        order = np.argsort(-s)
        out[name] = {"p@10": float(h[order[:10]].mean()), "p@20": float(h[order[:20]].mean()),
                     "p@50": float(h[order[:50]].mean()),
                     "spearman": float(spearmanr(s, obs).statistic)}
    if base is not None:                       # strictly ordered: rank the baseline, score the outcome
        sb = np.array([base.get(m, 0.0) for m in cands])
        order = np.argsort(-sb)
        out["persistence_baseline"] = {"p@10": float(h[order[:10]].mean()),
                                       "p@20": float(h[order[:20]].mean()),
                                       "p@50": float(h[order[:50]].mean()),
                                       "spearman": float(spearmanr(sb, obs).statistic)}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(load_rows())
    g11 = {r["mutation"]: {k: float(r[k] or 0) for k in
                           ("train_max_freq", "last_train_freq", "pred_fitness",
                            "pred_fitness_plus_escape", "dapt_pllr")}
           for r in csv.DictReader(open(G11), delimiter="\t")}
    cands = list(g11)
    pub = json.loads(PUB.read_text())
    res = {"manifest": str(MANIFEST), "n_rows_in_manifest": len(rows)}

    # ---- 1. reproduce the published endpoint ----
    n_all, cnt_all = freq_table(rows, keep=lambda r: r["collection_date"] >= WINDOW_START)
    r1 = endpoint(n_all, cnt_all, cands, g11)
    res["published"] = r1
    diffs = []
    for name in RANKINGS:
        for k in ("p@10", "p@20", "p@50"):
            if abs(r1[name][k] - pub["topk"][name][k]) > 1e-12:
                diffs.append((name, k, r1[name][k], pub["topk"][name][k]))
        if abs(r1[name]["spearman"] - pub["topk"][name]["spearman_vs_window_freq"]) > 1e-9:
            diffs.append((name, "spearman", r1[name]["spearman"], pub["topk"][name]["spearman_vs_window_freq"]))
    if r1["n_hits"] != pub["n_candidates_hit"]:
        diffs.append(("hits", r1["n_hits"], pub["n_candidates_hit"]))
    res["reproduction_diffs"] = diffs
    pairs_c = sum(cnt_all.get(m, 0) for m in cands)
    pairs_n = sum(v for m, v in cnt_all.items() if m not in g11)
    res["novel_pair_share"] = pairs_n / max(1, pairs_c + pairs_n)
    res["novel_pair_share_published"] = (pub["window_mutation_pairs_novel"] /
                                         max(1, pub["window_mutation_pairs_cohort"] + pub["window_mutation_pairs_novel"]))

    # ---- 2. QC filter ----
    n_qc, cnt_qc = freq_table(rows, keep=lambda r: r["collection_date"] >= WINDOW_START
                              and r["qc_status"] in ("good", "mediocre"))
    res["qc_good_mediocre"] = endpoint(n_qc, cnt_qc, cands, g11)

    # ---- 3. censoring ----
    n_tail, cnt_tail = freq_table(rows, keep=lambda r: WINDOW_START <= r["collection_date"] < "2026-07-01")
    res["drop_last_two_months"] = endpoint(n_tail, cnt_tail, cands, g11)
    n_core, cnt_core = freq_table(rows, keep=lambda r: WINDOW_START <= r["collection_date"] < "2026-04-01")
    res["high_volume_core_to_2026_03"] = endpoint(n_core, cnt_core, cands, g11)

    # ---- 4. month-balanced endpoint ----
    per_month, per_month_n = defaultdict(Counter), Counter()
    for r in rows:
        d = r["collection_date"]
        if d < WINDOW_START:
            continue
        mo = d[:7]
        per_month_n[mo] += 1
        for m in r["muts"]:
            per_month[mo][m] += 1
    months = sorted(per_month_n)
    bal = {m: float(np.mean([per_month[mo].get(m, 0) / per_month_n[mo] for mo in months]))
           for m in set().union(*[set(c) for c in per_month.values()])}
    obs_b = np.array([bal.get(m, 0.0) for m in cands])
    hb = obs_b >= HIT
    mb = {"months": months, "n_hits": int(hb.sum()), "base_rate": float(hb.mean())}
    for name, key in RANKINGS.items():
        s = np.array([g11[m][key] for m in cands])
        o = np.argsort(-s)
        mb[name] = {"p@10": float(hb[o[:10]].mean()), "p@20": float(hb[o[:20]].mean()),
                    "p@50": float(hb[o[:50]].mean()), "spearman": float(spearmanr(s, obs_b).statistic)}
    res["month_balanced"] = mb

    # ---- 5. strictly ordered W1 -> W2 (full-depth G30 Q3) ----
    n1, c1 = freq_table(rows, keep=lambda r: WINDOW_START <= r["collection_date"] <= "2025-12-31")
    n2, c2 = freq_table(rows, keep=lambda r: "2026-01-01" <= r["collection_date"] <= "2026-09-01")
    base = {m: c1.get(m, 0) / n1 for m in cands}
    res["ordered_w1_to_w2"] = {"w1": {"window": [WINDOW_START, "2025-12-31"], "n_sequences": n1},
                               "w2": {"window": ["2026-01-01", "2026-09-01"], "n_sequences": n2},
                               **endpoint(n2, c2, cands, g11, base=base)}
    res["ordered_w1_to_w2"]["n_w1_hits"] = int(sum(1 for m in cands if base[m] >= HIT))

    (OUT / "acceptance.json").write_text(json.dumps(res, indent=1))

    # ---- markdown ----
    L = ["# Full-depth prospective leg — acceptance", "",
         f"Manifest: `{MANIFEST.name}` ({len(rows):,} rows). Independent recomputation; "
         "the published endpoint is reproduced from the manifest without reusing the metrics script.", ""]
    L += [f"- reproduction diffs vs `prospective_metrics.json`: **{len(diffs)}** "
          f"({'exact' if not diffs else diffs})",
          f"- novel mutation-sequence pair share: **{res['novel_pair_share']:.4f}** "
          f"(published {res['novel_pair_share_published']:.4f})", "",
          "| variant | n seqs | hits | base | DAPT p@10 | v3 p@10 | prevalence p@10 | DAPT ρ | prevalence ρ |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def line(tag, d):
        return (f"| {tag} | {d['n_sequences']:,} | {d['n_hits']} | {d['base_rate']:.3f} | "
                f"{d['dapt_pllr']['p@10']:.2f} | {d['pred_fitness_plus_escape']['p@10']:.2f} | "
                f"{d['baseline_last_train_freq']['p@10']:.2f} | {d['dapt_pllr']['spearman']:.3f} | "
                f"{d['baseline_last_train_freq']['spearman']:.3f} |")
    L.append(line("**published (all QC)**", r1))
    L.append(line("QC good+mediocre only", res["qc_good_mediocre"]))
    L.append(line("drop under-ascertained tail (≥2026-07)", res["drop_last_two_months"]))
    L.append(line("high-volume core (to 2026-03)", res["high_volume_core_to_2026_03"]))
    L.append(f"| month-balanced (2,000-weight) | — | {mb['n_hits']} | {mb['base_rate']:.3f} | "
             f"{mb['dapt_pllr']['p@10']:.2f} | {mb['pred_fitness_plus_escape']['p@10']:.2f} | "
             f"{mb['baseline_last_train_freq']['p@10']:.2f} | {mb['dapt_pllr']['spearman']:.3f} | "
             f"{mb['baseline_last_train_freq']['spearman']:.3f} |")
    o = res["ordered_w1_to_w2"]
    L += ["", "## Strictly ordered W1 → W2 (full-depth G30 Q3)", "",
          f"W1 {o['w1']['window'][0]} → {o['w1']['window'][1]}: {o['w1']['n_sequences']:,} sequences "
          f"({o['n_w1_hits']} cohort hits at ≥1%). W2 {o['w2']['window'][0]} → {o['w2']['window'][1]}: "
          f"{o['w2']['n_sequences']:,} sequences, {o['n_hits']} hits.", "",
          "| ranking | p@10 | p@20 | p@50 | Spearman vs W2 freq |", "|---|---:|---:|---:|---:|"]
    for name in ["persistence_baseline"] + list(RANKINGS):
        L.append(f"| {name} | {o[name]['p@10']:.2f} | {o[name]['p@20']:.2f} | "
                 f"{o[name]['p@50']:.2f} | {o[name]['spearman']:.3f} |")
    (OUT / "ACCEPTANCE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
