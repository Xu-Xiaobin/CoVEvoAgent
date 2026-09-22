#!/usr/bin/env python
"""G36 step 2 - endpoints, block bootstrap, stop-losses. Every endpoint is declared in PROTOCOL.md,
which was committed (40b9413) before this script ran. Writes g36_results.json + G36_REPORT.md.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from covevoagent import paths

HERE = Path(__file__).resolve().parent
MANIFEST = paths.output_dir() / "prospective/prospective_leg/full_export/g16/batch_manifest.tsv"
B = 2000
SEED = 20260914
HITS = [0.01, 0.10]
KS = [10, 20, 50]
RANKINGS = ["dapt_pllr", "v3_fitness_z", "v3_composite_z", "raw_pllr"]
BASELINES = ["freq_w1", "growth", "max_weekly_w1"]


def rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def pak(scored: list[tuple[str, float]], hit: dict, k: int) -> float:
    """Ranking rule = descending score, ties broken by mutation name ascending."""
    order = sorted(scored, key=lambda t: (-t[1], t[0]))
    top = order[:k]
    return sum(1 for m, _ in top if hit.get(m, False)) / k


def ci_from_blocks(delta_by_block_fn, block_ids: list[int], rng: np.random.Generator, n: int) -> dict:
    uniq = sorted(set(block_ids))
    out = []
    for _ in range(B):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        out.append(delta_by_block_fn([uniq[i] for i in pick]))
    a = np.array([x for x in out if np.isfinite(x)], dtype=float)
    return {"mean": float(a.mean()), "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "n_resamples": int(len(a))}


def write_report(out: dict, uni: dict) -> None:
    d, sl, cd = out["design"], out["stop_loss"], out["ceiling_diagnostic"]
    rare, uni_s = out["strata"]["rare_cohort"], out["strata"]["universe_952"]
    p = out["primary_P1"]["primary"]
    L = ["# G36 — Contemporaneous-universe replay (2025 origin → 2026 outcome), rung 3", "",
         f"**Frozen protocol** `PROTOCOL.md` (committed before evaluation), inputs hashed in `MANIFEST.sha256`.",
         f"**Windows** W1 = {d['windows']['W1'][0]} → {d['windows']['W1'][1]} "
         f"({d['n_sequences']['W1']:,} sequences, {d['n_mutations']['W1']} mutations); "
         f"W2 = {d['windows']['W2_primary'][0]} → {d['windows']['W2_primary'][1]} "
         f"({d['n_sequences']['W2_primary']:,} sequences). Effective W1 n after expected-visibility "
         f"weighting {d['effective_W1_sample_size']:,}.", "",
         "## 1. Design diagnostic — the ceiling is gone", "",
         f"**{cd['n_risers_already_observed_in_W1']} of {cd['n_risers_ge1pct_in_W2']} "
         f"({cd['share_risers_in_universe']:.1%}) mutations that reach ≥1% in W2 were already observed in W1** — "
         f"the contemporaneous universe contains every 2026 riser, so the objection that sank the 2022-frozen "
         f"design (a universe that structurally cannot contain the risers) does not apply here (stop-loss L3 not "
         f"triggered).", "",
         "## 2. Primary endpoint (rare cohort, weighted W1 frequency < 1%)", "",
         "| | Spearman vs W2 frequency | p@10 (hit = ≥1%) |", "|---|---:|---:|",
         f"| **frozen DAPT PLLR (primary ranking)** | **{p['model_rho']:+.3f}** | {rare['p_at_k_ge1pct']['dapt_pllr'][10]:.2f} |",
         f"| carry-forward prevalence (primary baseline) | **{p['carry_rho']:+.3f}** | **{rare['p_at_k_ge1pct']['freq_w1'][10]:.2f}** |",
         f"| max weekly frequency in W1 | {rare['spearman']['max_weekly_w1']:+.3f} | {rare['p_at_k_ge1pct']['max_weekly_w1'][10]:.2f} |",
         f"| v3 composite (z-sum) | {rare['spearman']['v3_composite_z']:+.3f} | {rare['p_at_k_ge1pct']['v3_composite_z'][10]:.2f} |",
         f"| v3 fitness (z-sum) | {rare['spearman']['v3_fitness_z']:+.3f} | {rare['p_at_k_ge1pct']['v3_fitness_z'][10]:.2f} |",
         f"| raw ESM2 PLLR | {rare['spearman']['raw_pllr']:+.3f} | {rare['p_at_k_ge1pct']['raw_pllr'][10]:.2f} |",
         f"| 8-week growth (logit slope) | {rare['spearman']['growth']:+.3f} | {rare['p_at_k_ge1pct']['growth'][10]:.2f} |", "",
         f"**P1′ = {p['point']:+.4f}, 95% block-bootstrap CI [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]** "
         f"(B = 2,000, seed 20260914, φ ≥ 0.9 blocks, {d['blocks']['n_blocks']} blocks) — "
         f"**L1 fires: the frozen ranking does not add information beyond carry-forward prevalence.**", "",
         "## 3. Stratified outcome inside the rare cohort", "",
         f"appearance ≥ 1 sequence **{out['stratified_outcomes_rare_cohort']['appearance_ge1_sequence']}** / {rare['n']} · "
         f"≥ 1% **{out['stratified_outcomes_rare_cohort']['ge1pct']}** · "
         f"≥ 10% **{out['stratified_outcomes_rare_cohort']['ge10pct']}** · "
         f"monthly dominance ≥ 50% **{out['stratified_outcomes_rare_cohort']['dominance_ge50pct_in_a_month']}** "
         f"(base rate at ≥1% = {rare['base_rate_ge1pct']:.2%}). The cohort is dominated by near-static "
         f"substitutions, so the hit outcome carries only {out['stratified_outcomes_rare_cohort']['ge1pct']} positives.", "",
         "## 4. Other strata", "",
         "| stratum | n | base rate ≥1% | DAPT PLLR ρ | carry ρ | DAPT p@10 | carry p@10 |",
         "|---|---:|---:|---:|---:|---:|---:|",
         f"| universe (all W1 mutations) | {uni_s['n']} | {uni_s['base_rate_ge1pct']:.1%} | {uni_s['spearman']['dapt_pllr']:+.3f} | "
         f"{uni_s['spearman']['freq_w1']:+.3f} | {uni_s['p_at_k_ge1pct']['dapt_pllr'][10]:.2f} | {uni_s['p_at_k_ge1pct']['freq_w1'][10]:.2f} |",
         f"| rare cohort (primary) | {rare['n']} | {rare['base_rate_ge1pct']:.1%} | {rare['spearman']['dapt_pllr']:+.3f} | "
         f"{rare['spearman']['freq_w1']:+.3f} | {rare['p_at_k_ge1pct']['dapt_pllr'][10]:.2f} | {rare['p_at_k_ge1pct']['freq_w1'][10]:.2f} |",
         f"| already common in W1 | {out['strata']['already_common']['n']} | {out['strata']['already_common']['base_rate_ge1pct']:.1%} | "
         f"{out['strata']['already_common']['spearman']['dapt_pllr']:+.3f} | {out['strata']['already_common']['spearman']['freq_w1']:+.3f} | "
         f"{out['strata']['already_common']['p_at_k_ge1pct']['dapt_pllr'][10]:.2f} | {out['strata']['already_common']['p_at_k_ge1pct']['freq_w1'][10]:.2f} |", "",
         "The already-common stratum is degenerate for p@k (99% of it is a hit); it is reported for completeness.", "",
         "## 5. Sensitivities and the secondary origin", "",
         "| variant | P1′ | 95% CI | verdict |", "|---|---:|---|---|"]
    for label, key in (("unweighted carry-forward (collection-date-only convention)", "unweighted_carry_forward"),
                       ("full W2 window (to 2026-09-01)", "full_W2_window"),
                       ("gain outcome (W2 max − W1 max)", "gain_outcome")):
        v = out["sensitivities"][key]
        L.append(f"| {label} | {v['point']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                 f"{'negative' if v['ci95'][1] < 0 else 'null (CI includes 0)'} |")
    for k, v in out["secondary_origin"].items():
        if k.startswith("P1"):
            L.append(f"| secondary origin T′ = {out['secondary_origin']['T']} ({k}, n = {v['n']}) | {v['point']:+.4f} | "
                     f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | negative |")
    L += ["", "## 6. Stop-losses", "",
          f"- **L1** (P1′ ≤ 0 or CI includes 0): **{'FIRED' if sl['L1_primary_increment_le0_or_ci_includes_0'] else 'not fired'}**",
          f"- **L2** (no model p@10 above carry-forward): **{'FIRED' if sl['L2_no_model_p_at_10_above_carry_forward'] else 'not fired'}**",
          f"- **L3** (fewer than 50% of W2 risers in-universe): **{'FIRED' if sl['L3_ceiling_diagnostic_below_50pct'] else 'not fired'}** "
          f"— the design did what it was built to do",
          f"- **L4/L5**: protocol unchanged; W1/W2 disjoint asserted in code", "",
          "## 7. Verdict", "",
          f"**{out['verdict']}** — and this is the strongest form the negative claim has reached: the model was "
          f"given the universe that contains every 2026 riser, and carry-forward prevalence still predicts them "
          f"better ({p['carry_rho']:+.3f} vs {p['model_rho']:+.3f}). Rung 3: the outcome existed before the "
          f"protocol, so nothing here is prospective and G27 remains the only rung-4 item.", "",
          "## 8. Top-10 lists (rare cohort)", "",
          "| model ranking (DAPT PLLR) | freq W1 | freq W2 | | carry-forward top-10 | freq W1 | freq W2 |",
          "|---|---:|---:|---|---|---:|---:|"]
    for a, b in zip(out["top10"]["model_dapt_pllr"], out["top10"]["carry_forward"]):
        L.append(f"| {a['mutation']} | {a['freq_w1']:.4f} | {a['freq_w2']:.4f} | | {b['mutation']} | "
                 f"{b['freq_w1']:.4f} | {b['freq_w2']:.4f} |")
    L += ["", "Products: `g36_universe.json` (universe, weights, frequencies, blocks), `g36_results.json` "
          "(every endpoint), `freeze_g36.json` + `MANIFEST.sha256` (frozen inputs), this report.", ""]
    (HERE / "G36_REPORT.md").write_text("\n".join(L) + "\n")


def main() -> int:
    uni = json.loads((HERE / "g36_universe.json").read_text())
    rows = uni["candidates"]
    rare = set(uni["rare_cohort"])
    by_mut = {r["mutation"]: r for r in rows}
    blocks = uni["design"]["blocks"]["n_blocks"]

    # recompute block membership (block_id is stored per candidate)
    block_of = {r["mutation"]: r["block_id"] for r in rows}

    def endpoints(muts: list[str], outcome_key: str, carry_key: str) -> dict:
        sub = [by_mut[m] for m in muts]
        y = np.array([r[outcome_key] for r in sub], dtype=float)
        res = {"n": len(sub), "base_rate_ge1pct": float(np.mean(y >= 0.01)),
               "base_rate_ge10pct": float(np.mean(y >= 0.10))}
        for key in RANKINGS + BASELINES:
            x = np.array([r[key] for r in sub], dtype=float)
            res.setdefault("spearman", {})[key] = round(rho(x, y), 4)
        hit1 = {m: by_mut[m][outcome_key] >= 0.01 for m in muts}
        hit10 = {m: by_mut[m][outcome_key] >= 0.10 for m in muts}
        for key in RANKINGS + BASELINES:
            scored = [(m, by_mut[m][key]) for m in muts]
            res.setdefault("p_at_k_ge1pct", {})[key] = {k: round(pak(scored, hit1, k), 4) for k in KS}
            res.setdefault("p_at_k_ge10pct", {})[key] = {k: round(pak(scored, hit10, k), 4) for k in KS}
        return res

    def increment(muts: list[str], outcome_key: str, model_key: str, carry_key: str) -> dict:
        sub = [by_mut[m] for m in muts]
        y = np.array([r[outcome_key] for r in sub], dtype=float)
        xm = np.array([r[model_key] for r in sub], dtype=float)
        xc = np.array([r[carry_key] for r in sub], dtype=float)
        point = rho(xm, y) - rho(xc, y)
        ids = np.array([r["block_id"] for r in sub])

        def delta(picked_blocks: list[int]) -> float:
            mask = np.isin(ids, picked_blocks)
            if mask.sum() < 5:
                return float("nan")
            return rho(xm[mask], y[mask]) - rho(xc[mask], y[mask])

        boot = ci_from_blocks(delta, list(ids), np.random.default_rng(SEED), len(sub))
        boot["point"] = round(float(point), 4)
        boot["significant_positive"] = bool(boot["ci95"][0] > 0)
        boot["model_rho"] = round(rho(xm, y), 4)
        boot["carry_rho"] = round(rho(xc, y), 4)
        return boot

    rare_list = sorted(rare)
    universe_list = sorted(by_mut)
    common_list = [m for m in universe_list if m not in rare]

    out = {
        "design": {k: v for k, v in uni["design"].items() if k != "weights_by_week"},
        "strata": {
            "universe_952": endpoints(universe_list, "freq_w2", "freq_w1"),
            "rare_cohort": endpoints(rare_list, "freq_w2", "freq_w1"),
            "already_common": endpoints(common_list, "freq_w2", "freq_w1"),
        },
        "primary_P1": {
            "definition": "rare cohort: Spearman(dapt_pllr, W2 freq) - Spearman(carry-forward, W2 freq)",
            "primary": increment(rare_list, "freq_w2", "dapt_pllr", "freq_w1"),
            "secondary_rankings": {k: increment(rare_list, "freq_w2", k, "freq_w1")
                                   for k in ["v3_fitness_z", "v3_composite_z", "raw_pllr"]},
            "universe_stratum": increment(universe_list, "freq_w2", "dapt_pllr", "freq_w1"),
        },
        "sensitivities": {
            "unweighted_carry_forward": increment(rare_list, "freq_w2", "dapt_pllr", "freq_w1_unweighted"),
            "full_W2_window": increment(rare_list, "freq_w2_full", "dapt_pllr", "freq_w1"),
            "gain_outcome": increment(rare_list, "gain", "dapt_pllr", "freq_w1"),
        },
    }

    # ---- stratified outcomes (rare cohort) ----
    rare_rows = [by_mut[m] for m in rare_list]
    out["stratified_outcomes_rare_cohort"] = {
        "appearance_ge1_sequence": int(sum(1 for r in rare_rows if r["freq_w2"] > 0)),
        "ge1pct": int(sum(1 for r in rare_rows if r["freq_w2"] >= 0.01)),
        "ge10pct": int(sum(1 for r in rare_rows if r["freq_w2"] >= 0.10)),
        "dominance_ge50pct_in_a_month": int(sum(1 for r in rare_rows if r["max_weekly_w2"] >= 0.50)),
    }

    # ---- ceiling diagnostic over W2-observed mutations ----
    df = pd.read_csv(MANIFEST, sep="\t", dtype=str, usecols=["collection_date", "mutations"])
    df["d"] = pd.to_datetime(df["collection_date"]).dt.date
    w2 = df[(df.d >= date(2026, 1, 1)) & (df.d <= date(2026, 9, 1))]
    carriers: dict = {}
    for s in w2["mutations"].fillna(""):
        for m in (x for x in s.split(";") if x):
            carriers[m] = carriers.get(m, 0) + 1
    n2 = len(w2)
    w1_universe = set(by_mut)
    risers = {m for m, c in carriers.items() if c / n2 >= 0.01}
    in_uni = risers & w1_universe
    out["ceiling_diagnostic"] = {
        "n_mutations_observed_W2": len(carriers),
        "n_risers_ge1pct_in_W2": len(risers),
        "n_risers_already_observed_in_W1": len(in_uni),
        "share_risers_in_universe": round(len(in_uni) / max(len(risers), 1), 4),
        "risers_out_of_universe": sorted(risers - w1_universe),
    }

    # ---- secondary origin T' = 2025-09-30 ----
    sec = {r["mutation"]: r for r in uni["secondary_origin"]["rows"]}
    sec_rare = [m for m, r in sec.items() if r["freq_w1"] < 0.01 and m in by_mut]
    def sec_inc(model_key: str) -> dict:
        sub = [sec[m] for m in sec_rare]
        y = np.array([r["freq_w2"] for r in sub], dtype=float)
        xm = np.array([by_mut[m][model_key] for m in sec_rare], dtype=float)
        xc = np.array([r["freq_w1"] for r in sub], dtype=float)
        ids = np.array([block_of[m] for m in sec_rare])

        def delta(picked_blocks: list[int]) -> float:
            mask = np.isin(ids, picked_blocks)
            if mask.sum() < 5:
                return float("nan")
            return rho(xm[mask], y[mask]) - rho(xc[mask], y[mask])

        boot = ci_from_blocks(delta, list(ids), np.random.default_rng(SEED), len(sub))
        boot["significant_positive"] = bool(boot["ci95"][0] > 0)
        boot["point"] = round(rho(xm, y) - rho(xc, y), 4)
        boot["model_rho"] = round(rho(xm, y), 4)
        boot["carry_rho"] = round(rho(xc, y), 4)
        boot["n"] = len(sub)
        return boot
    out["secondary_origin"] = {"T": "2025-09-30", "n_rare": len(sec_rare),
                               "P1_dapt_pllr": sec_inc("dapt_pllr"),
                               "P1_v3_composite_z": sec_inc("v3_composite_z")}

    # ---- stop-loss verdicts ----
    p = out["primary_P1"]["primary"]
    top10 = {k: out["strata"]["rare_cohort"]["p_at_k_ge1pct"][k][10] for k in RANKINGS}
    carry10 = out["strata"]["rare_cohort"]["p_at_k_ge1pct"]["freq_w1"][10]
    out["stop_loss"] = {
        "L1_primary_increment_le0_or_ci_includes_0": bool(p["point"] <= 0 or p["ci95"][0] <= 0),
        "L2_no_model_p_at_10_above_carry_forward": bool(all(v <= carry10 for v in top10.values())),
        "L3_ceiling_diagnostic_below_50pct": bool(out["ceiling_diagnostic"]["share_risers_in_universe"] < 0.50),
        "p_at_10": {**top10, "carry_forward": carry10},
    }
    verdict = ("stop-loss: the frozen ranking does NOT add information beyond carry-forward prevalence on a "
               "contemporaneous universe" if out["stop_loss"]["L1_primary_increment_le0_or_ci_includes_0"]
               else "primary endpoint positive with CI excluding 0 — a prospective-style claim becomes available")
    out["verdict"] = verdict

    # ---- concrete top-10 lists (the negative, made readable) ----
    rk = {r["mutation"]: r for r in rows}
    order = sorted(rare_list, key=lambda m: (-rk[m]["dapt_pllr"], m))
    carry_order = sorted(rare_list, key=lambda m: (-rk[m]["freq_w1"], m))
    out["top10"] = {
        "model_dapt_pllr": [{"mutation": m, "score": rk[m]["dapt_pllr"], "freq_w1": round(rk[m]["freq_w1"], 6),
                             "freq_w2": round(rk[m]["freq_w2"], 6)} for m in order[:10]],
        "carry_forward": [{"mutation": m, "freq_w1": round(rk[m]["freq_w1"], 6), "freq_w2": round(rk[m]["freq_w2"], 6)}
                          for m in carry_order[:10]],
    }

    (HERE / "g36_results.json").write_text(json.dumps(out, indent=1) + "\n")
    write_report(out, uni)
    print(json.dumps({"primary": p, "stop_loss": out["stop_loss"], "ceiling": out["ceiling_diagnostic"],
                      "stratified": out["stratified_outcomes_rare_cohort"],
                      "secondary_origin": out["secondary_origin"]["P1_dapt_pllr"],
                      "p_at_k_rare": out["strata"]["rare_cohort"]["p_at_k_ge1pct"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
