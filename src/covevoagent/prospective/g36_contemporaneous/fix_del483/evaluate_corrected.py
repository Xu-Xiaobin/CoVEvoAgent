#!/usr/bin/env python
"""G36 correction step 4 - endpoints on the corrected universe, in both reference frames.

Reports (a) the corrected ancestral-frame P1' (the §31 endpoint, re-run), (b) arm B's background-frame
PB1 (both wt conventions), (c) the paired contrast, (d) p@k, (e) the re-anchored subset, and (f) the
comparison against the superseded labels. Same blocks, same bootstrap (B=2000, seed 20260914).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
B, SEED, KS = 2000, 20260914, [10, 20, 50]


def rho(x, y):
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def pak(rows, key, hit_key, k):
    order = sorted(rows, key=lambda r: (-r[key], r["mutation"]))
    return sum(1 for r in order[:k] if r[hit_key]) / k


def inc(rows, key, outcome="freq_w2", carry="freq_w1"):
    y = np.array([r[outcome] for r in rows], float)
    xm = np.array([r[key] for r in rows], float)
    xc = np.array([r[carry] for r in rows], float)
    ids = np.array([r["block_id"] for r in rows])
    uniq = sorted(set(ids))
    rng = np.random.default_rng(SEED)
    deltas = []
    for _ in range(B):
        pick = set(rng.choice(len(uniq), size=len(uniq), replace=True).tolist())
        mask = np.isin(ids, list(pick))
        if mask.sum() < 5:
            continue
        deltas.append(rho(xm[mask], y[mask]) - rho(xc[mask], y[mask]))
    a = np.array(deltas, float)
    point = rho(xm, y) - rho(xc, y)
    return {"n": len(rows), "point": round(float(point), 4),
            "ci95": [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)],
            "model_rho": round(rho(xm, y), 4), "carry_rho": round(rho(xc, y), 4),
            "significant_positive": bool(np.percentile(a, 2.5) > 0)}


def main() -> int:
    uni = json.loads((HERE / "corrected_universe.json").read_text())
    scores = {r["mutation"]: r for r in csv.DictReader(open(HERE / "corrected_scores.tsv"), delimiter="\t")}
    rare = set(uni["rare_cohort"])
    rows = []
    for c in uni["candidates"]:
        s = scores.get(c["mutation"], {})
        r = dict(c)
        r["rare"] = c["mutation"] in rare
        r["hit1"] = c["freq_w2"] >= 0.01
        r["hit10"] = c["freq_w2"] >= 0.10
        for k_src, k_dst in (("anc_dapt_pllr", "anc_dapt"), ("anc_raw_pllr", "anc_raw"),
                             ("bg_dapt_pllr", "bg_dapt"), ("bg_raw_pllr", "bg_raw"),
                             ("bg_dapt_pllr_ancwt", "bg_dapt_ancwt"),
                             ("bg_raw_pllr_ancwt", "bg_raw_ancwt")):
            if k_src in s and s[k_src] not in ("", None):
                r[k_dst] = float(s[k_src])
        r["bg_available"] = int("bg_dapt" in r)
        try:
            r["reanchored"] = int(s.get("reanchored") or 0)
        except (TypeError, ValueError):
            r["reanchored"] = 0
        rows.append(r)

    rare_rows = [r for r in rows if r["rare"]]
    paired = [r for r in rare_rows if r["bg_available"]]
    out = {"universe": {"n": len(rows), "n_rare": len(rare_rows), "n_rare_paired": len(paired),
                        "base_rate_ge1pct_rare": round(np.mean([r["hit1"] for r in rare_rows]), 4),
                        "blocks": uni["design"]["blocks"]["n_blocks"],
                        "effective_W1_n": uni["design"]["effective_W1_n"]},
           "ancestral_frame_corrected": {
               "dapt": inc(rare_rows, "anc_dapt"), "raw": inc(rare_rows, "anc_raw"),
               "carry_only": inc(rare_rows, "freq_w1")},
           "arm_b_background_frame": {
               "convB_from_background_residue": {"dapt": inc(paired, "bg_dapt"), "raw": inc(paired, "bg_raw")},
               "convA_named_ancestral_wt_G34_reanchored_subset": {
                   "dapt": inc([r for r in paired if "bg_dapt_ancwt" in r], "bg_dapt_ancwt")
                   if any("bg_dapt_ancwt" in r for r in paired) else None,
                   "note": "identical to convention B where the background residue equals the named wt, so "
                           "it is reported on the re-anchored subset where the two conventions differ"},
               "ancestral_on_same_paired_subset": {"dapt": inc(paired, "anc_dapt")}},
           "paired_contrast_rho_bg_minus_anc": {
               "spearman_bg": round(rho(np.array([r["bg_dapt"] for r in paired]),
                                        np.array([r["freq_w2"] for r in paired])), 4),
               "spearman_anc": round(rho(np.array([r["anc_dapt"] for r in paired]),
                                         np.array([r["freq_w2"] for r in paired])), 4)},
           "p_at_k_rare": {k: {str(kk): round(pak([r for r in rare_rows if k in r], k, "hit1", kk), 4)
                                for kk in KS}
                           for k in ("anc_dapt", "bg_dapt", "freq_w1", "growth", "max_weekly_w1")}}

    # re-anchored subset (positions where the background differs from the Wuhan wild-type)
    reanch = [r for r in paired if r["reanchored"] == 1]
    if len(reanch) >= 10:
        out["reanchored_subset"] = {
            "n": len(reanch),
            "ancestral": inc(reanch, "anc_dapt"), "background": inc(reanch, "bg_dapt"),
            "note": "the subset G34 identified as where the reference frame actually matters"}
    # superseded labels, for the defect's impact statement
    try:
        old = json.loads((HERE.parent / "g36_results.json").read_text())
        out["impact_of_the_defect"] = {
            "superseded_universe": old["strata"]["universe_952"]["n"],
            "superseded_rare_cohort": old["strata"]["rare_cohort"]["n"],
            "superseded_P1_point": old["primary_P1"]["primary"]["point"],
            "superseded_P1_ci": old["primary_P1"]["primary"]["ci95"],
            "superseded_model_rho": old["primary_P1"]["primary"]["model_rho"],
            "superseded_carry_rho": old["primary_P1"]["primary"]["carry_rho"],
            "corrected_universe": len(rows), "corrected_rare_cohort": len(rare_rows)}
    except Exception as exc:  # keep the run honest if the artifact moved
        out["impact_of_the_defect"] = {"error": str(exc)}

    p = out["ancestral_frame_corrected"]["dapt"]
    b = out["arm_b_background_frame"]["convB_from_background_residue"]["dapt"]
    out["verdict"] = {
        "corrected_ancestral_L1_fires": bool(p["point"] <= 0 or p["ci95"][0] <= 0),
        "armB_LB1_fires": bool(b["point"] <= 0 or b["ci95"][0] <= 0),
        "armB_changes_the_verdict": bool(b["point"] > 0 and b["ci95"][0] > 0),
        "reading": ("the corrected ancestral frame still loses to carry-forward, and moving the reference "
                    "frame to the era's dominant background does not change that"
                    if (p["point"] <= 0 and b["point"] <= 0) else
                    "the reference frame changes the verdict - §31 must be revised")}
    (HERE / "corrected_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
