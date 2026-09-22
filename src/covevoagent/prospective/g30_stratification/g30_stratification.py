#!/usr/bin/env python
"""G30 - outcome stratification, non-overlapping sub-windows, set endpoints, effective n.

Closes report 17.2 questions Q2 ("will appear" vs "will expand" - the prospective leg used one
1% threshold for both) and Q3 ("is the temporal extrapolation one lucky split" - multiple time
points are not multiple independent events), plus the two metric families the project had never
reported (DeepCoV-style set overlap; the effective independent sample size).

Everything is computed from data already on disk, on the G27 pre-registration strata and blocks:
  candidate universe : stratum A (552 G11 cohort) and stratum B (89 novel), frozen in the G27 payload
  scores             : frozen 2022-12 models, single source
  outcomes           : carrier counts in the prospective window (>=2025-07-10) and in two
                       non-overlapping sub-windows W1 (2025-07-10..2025-12-31) / W2 (2026-01-01..)
  strata levels      : L0 appearance (>=1 sequence) / L1 >=1% / L2 >=10% / L3 monthly dominance (>=50%)

Claim boundary: retrospective scoring audit on an observed window (same boundary as G28); rung-4
prospective evidence is G27.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

LEG = paths.output_dir() / "prospective/prospective_leg"
HERE = Path(__file__).resolve().parent
MANIFEST = LEG / "g16/batch_manifest.tsv"
SCORES = LEG / "g16/scores.tsv"
PAYLOAD = LEG / "prereg_v2/frozen_predictions_v2.json"

WINDOW = ("2025-07-10", "2026-09-01")
W1 = ("2025-07-10", "2025-12-31")
W2 = ("2026-01-01", "2026-09-01")
LEVELS = [("L0_appearance", 0.0), ("L1_ge_1pct", 0.01), ("L2_ge_10pct", 0.10)]
DOMINANCE = 0.50
TOPK = [10, 20, 50]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def main() -> int:
    payload = json.loads(PAYLOAD.read_text())
    sc = {r["mutation"]: r for r in csv.DictReader(open(SCORES), delimiter="\t")}
    zref = payload["z_references"]

    def comp(s):
        return ((float(s["v3_ACE2_binding"]) - zref["ACE2_binding"]["mean"]) / zref["ACE2_binding"]["std"]
                + (float(s["v3_RBD_expression"]) - zref["RBD_expression"]["mean"]) / zref["RBD_expression"]["std"]
                + (float(s["v3_LY_CoV1404_escape"]) - zref["LY_CoV1404_escape"]["mean"]) / zref["LY_CoV1404_escape"]["std"])

    rows = [r for r in csv.DictReader(open(MANIFEST), delimiter="\t") if r.get("collection_date")]

    def stats(lo, hi):
        sel = [r for r in rows if lo <= r["collection_date"] <= hi]
        counts, monthly = Counter(), defaultdict(Counter)
        for r in sel:
            for m in filter(None, r["mutations"].split(";")):
                counts[m] += 1
                monthly[m][r["collection_date"][:7]] += 1
        n = len(sel)
        mseq = Counter(r["collection_date"][:7] for r in sel)
        freq = {m: c / n for m, c in counts.items()} if n else {}
        maxm = {m: max(c / max(mseq[mm], 1) for mm, c in per.items()) for m, per in monthly.items()}
        return {"n": n, "counts": counts, "freq": freq, "max_monthly": maxm}

    full, s1, s2 = stats(*WINDOW), stats(*W1), stats(*W2)

    out = {
        "design": {"window": WINDOW, "sub_windows": {"W1": W1, "W2": W2},
                   "levels": [l for l, _ in LEVELS] + ["L3_monthly_dominance_ge_50pct"],
                   "dominance": DOMINANCE, "topk": TOPK,
                   "claim_boundary": ("retrospective scoring audit on an observed window; Q2/Q3 answers only, "
                                      "no prospective claim (that is G27)")},
        "windows": {"full": {"n_sequences": full["n"], "n_mutations": len(full["freq"])},
                    "W1": {"n_sequences": s1["n"], "n_mutations": len(s1["freq"])},
                    "W2": {"n_sequences": s2["n"], "n_mutations": len(s2["freq"])}},
        "strata": {},
    }

    for skey in ("stratum_a_cohort", "stratum_b_novel"):
        muts = [m["mutation"] for m in payload["candidate_universe"][skey]["mutations"]]
        blk = [m["block_id"] for m in payload["candidate_universe"][skey]["mutations"]]
        entry = {"n": len(muts), "n_blocks": len(set(blk))}
        # frozen scores: read them from the G27 payload, i.e. one consistent source per stratum
        # (stratum A carries the 2022-12 merged-table values; stratum B the batch-scored ones)
        cand = payload["candidate_universe"][skey]["mutations"]
        scores = {}
        for key in ("dapt_pllr", "v3_composite", "v3_fitness", "raw_pllr"):
            if all(key in m for m in cand):
                scores[key] = np.array([float(m[key]) for m in cand], float)
        # frozen baselines from the payload where they exist
        for key in ("baseline_last_train_freq", "baseline_train_max_freq"):
            if all(key in m for m in cand):
                scores[key] = np.array([m[key] for m in cand], float)
        # NOTE: the payload's `baseline_prereg_window_freq` is measured over the SAME window that
        # supplies the outcome here, so it is circular for the full-window tables and is therefore
        # NOT included as a ranking; the strictly-ordered comparison below uses the W1 frequency
        # (2025-07-10..2025-12-31) to predict the W2 outcome instead.

        f_full = np.array([full["freq"].get(m, 0.0) for m in muts])
        f1 = np.array([s1["freq"].get(m, 0.0) for m in muts])
        f2 = np.array([s2["freq"].get(m, 0.0) for m in muts])
        mx_full = np.array([full["max_monthly"].get(m, 0.0) for m in muts])
        mx2 = np.array([s2["max_monthly"].get(m, 0.0) for m in muts])

        def hits(arr, level):
            if level == "L3_monthly_dominance_ge_50pct":
                return arr >= DOMINANCE
            return arr >= dict(LEVELS)[level] if level != "L0_appearance" else arr > 0

        # ---- Q2: stratified p@k per level, per ranking ----
        if skey == "stratum_b_novel":
            entry["L0_note"] = ("appearance is 1.00 by construction for stratum B: these mutations were "
                                "selected by being observed in the window, so L0 carries no information here "
                                "and only L1-L3 are meaningful for this stratum")
        entry["Q2_stratified_hit_rates"] = {
            lvl: {"n_hits": int(hits(mx_full if lvl.startswith("L3") else f_full, lvl).sum()),
                  "rate": round(float(hits(mx_full if lvl.startswith("L3") else f_full, lvl).mean()), 4)}
            for lvl in [l for l, _ in LEVELS] + ["L3_monthly_dominance_ge_50pct"]}
        entry["Q2_stratified_p_at_k"] = {}
        for lvl in [l for l, _ in LEVELS] + ["L3_monthly_dominance_ge_50pct"]:
            arr = mx_full if lvl.startswith("L3") else f_full
            h = hits(arr, lvl)
            per = {}
            for name, s in scores.items():
                order = list(np.argsort(-np.asarray(s, float), kind="stable"))
                per[name] = {f"p@{k}": round(float(h[order[:k]].mean()), 4) for k in TOPK if len(order) >= k}
            entry["Q2_stratified_p_at_k"][lvl] = per

        # ---- Q3: non-overlapping sub-windows ----
        h1, h2 = f1 > 0, f2 > 0
        l1_h1, l1_h2 = f1 >= 0.01, f2 >= 0.01
        jac = lambda a, b: (len(set(np.where(a)[0]) & set(np.where(b)[0])) /
                            max(len(set(np.where(a)[0]) | set(np.where(b)[0])), 1))
        both = int((l1_h1 & l1_h2).sum())
        entry["Q3_subwindows"] = {
            "appearance_W1": int(h1.sum()), "appearance_W2": int(h2.sum()),
            "ge1pct_W1": int(l1_h1.sum()), "ge1pct_W2": int(l1_h2.sum()),
            "ge1pct_in_both": both,
            "ge1pct_W1_only": int((l1_h1 & ~l1_h2).sum()), "ge1pct_W2_only": int((~l1_h1 & l1_h2).sum()),
            "jaccard_ge1pct_W1_W2": round(jac(l1_h1, l1_h2), 4),
            "spearman_freq_W1_vs_W2": round(spearman(f1, f2), 4),
            "spearman_appearance_W1_vs_W2": round(spearman(h1.astype(float), h2.astype(float)), 4),
            "repeat_hit_share": round(both / max(int((l1_h1 | l1_h2).sum()), 1), 4),
        }
        # strictly-ordered per-sub-window metrics: W1 score -> W2 outcome, W2 score -> ... (same frozen score)
        entry["Q3_per_subwindow_spearman"] = {
            name: {"vs_W1_freq": round(spearman(s, f1), 4), "vs_W2_freq": round(spearman(s, f2), 4),
                   "vs_full_freq": round(spearman(s, f_full), 4)}
            for name, s in scores.items()}

        # ---- Q3b: strictly ordered W1 -> W2 comparison (non-circular) ----
        entry["Q3b_ordered_W1_to_W2"] = {
            "predictor_W1_freq": {f"p@{k}": round(float(hits(f2, "L1_ge_1pct")[
                np.argsort(-f1, kind="stable")[:k]].mean()), 4) for k in TOPK},
            "models": {name: {f"p@{k}": round(float(hits(f2, "L1_ge_1pct")[
                np.argsort(-np.asarray(s_, float), kind="stable")[:k]].mean()), 4) for k in TOPK}
                       for name, s_ in scores.items()},
            "outcome": "W2 (2026-01-01..2026-09-01) frequency >= 1%",
            "note": "the only non-circular set comparison in this stratum for the observed window",
        }

        # ---- effective sample size (Kish design effect over the frozen blocks) ----
        # rho_bar = mean pairwise phi (co-occurrence correlation) *within* blocks, measured on the
        # pre-registration window's presence matrix -- the same statistic that defined the blocks.
        idx = {m: i for i, m in enumerate(muts)}
        win_rows = [r for r in rows if WINDOW[0] <= r["collection_date"] <= WINDOW[1]]
        M = np.zeros((len(win_rows), len(muts)), dtype=np.int8)
        for i, r in enumerate(win_rows):
            for m in filter(None, r["mutations"].split(";")):
                if m in idx:
                    M[i, idx[m]] = 1
        groups = defaultdict(list)
        for i, b in enumerate(blk):
            groups[b].append(i)
        sizes = np.array([len(v) for v in groups.values()], float)
        within = []
        for v in groups.values():
            if len(v) < 2:
                continue
            X = M[:, v].astype(float)
            if X.shape[1] < 2 or X.std() == 0:
                continue
            C = np.corrcoef(X, rowvar=False)
            iu = np.triu_indices_from(C, k=1)
            vals = C[iu][np.isfinite(C[iu])]
            if vals.size:
                within.append(float(vals.mean()))
        mbar = float(sizes.mean())
        rho_bar = float(np.mean(within)) if within else 0.0
        n = len(muts)
        design = 1 + (mbar - 1) * rho_bar
        n_eff = n / design if design > 0 else float(n)
        entry["effective_n"] = {
            "nominal_n": n, "n_blocks": len(groups), "mean_block_size": round(mbar, 3),
            "mean_within_block_phi": round(rho_bar, 4),
            "kish_design_effect": round(design, 3),
            "n_effective_kish": round(n_eff, 1),
            "n_effective_lower_bound_n_blocks": len(groups),
            "n_blocks_with_size_ge_2": int(sum(1 for s_ in sizes if s_ >= 2)),
            "interpretation": ("nominal n over-counts independent evidence; the block structure is the unit "
                              "used for every interval in G27/G28/G29"),
        }

        # ---- set endpoints vs realised dominant set (DeepCoV-style) ----
        dom_idx = set(np.where(hits(mx_full, "L3_monthly_dominance_ge_50pct"))[0])
        top10_idx = set(np.where(hits(mx_full, "L2_ge_10pct"))[0])
        entry["set_endpoints"] = {"n_dominant_L3": len(dom_idx), "n_ge_10pct": len(top10_idx)}
        for name, s in scores.items():
            order = list(np.argsort(-np.asarray(s, float), kind="stable"))
            for k in (10, 20):
                if len(order) < k:
                    continue
                sel = set(order[:k])
                entry["set_endpoints"][f"{name}_top{k}"] = {
                    "jaccard_vs_L2_ge10pct": round(len(sel & top10_idx) / max(len(sel | top10_idx), 1), 4),
                    "jaccard_vs_L3_dominant": round(len(sel & dom_idx) / max(len(sel | dom_idx), 1), 4),
                    "recall_of_L3": round(len(sel & dom_idx) / max(len(dom_idx), 1), 4)}
        out["strata"][skey] = entry

    (HERE / "g30_stratification.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"windows": out["windows"],
                      "summary": {k: {"n": v["n"], "blocks": v["n_blocks"],
                                      "hit_rates": v["Q2_stratified_hit_rates"],
                                      "dapt_p_at_k": {lvl: v["Q2_stratified_p_at_k"][lvl].get("dapt_pllr")
                                                      for lvl in v["Q2_stratified_p_at_k"]},
                                      "Q3": v["Q3_subwindows"], "n_eff": v["effective_n"]["n_effective_kish"]}
                                  for k, v in out["strata"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
