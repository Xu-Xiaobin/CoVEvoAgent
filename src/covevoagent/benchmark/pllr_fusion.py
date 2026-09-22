#!/usr/bin/env python
"""P0-4 — TranceptEVE-style raw+DAPT PLLR weighted fusion (zero-shot probe).

fused = w * z(raw_esm_pllr) + (1-w) * z(dapt_pllr), z-scored with TRAIN-split
statistics. Protocol (honest, no test-set tuning):
  - pick w* per assay on the position-held-out VALID split (grid 0..1, 0.05);
  - evaluate on TEST with w* and with the default w=0.5;
  - compare against the better of the two single scorers.
Downstream probes: G11 forecast cohort (train_max<1%) Spearman vs frequency
gain; P0-2 VOC hit-rate on the 3,778-mutation pool (w=0.5 + w* transfer).

Outputs -> output/p0_short_tasks/p0_pllr_fusion.json (+ .png)
"""
import csv
import json
from pathlib import Path

import numpy as np
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
PREP = ROOT / "prepared/dms_v3"
G11 = ROOT / "output/fitness_forecast/mutation_scores.tsv"
G11M = ROOT / "output/fitness_forecast/fitness_forecast_merged.tsv"
P02 = ROOT / "output/p0_short_tasks/p0_voc_hitrate.json"
OUT = ROOT / "output/p0_short_tasks/p0_pllr_fusion.json"
GRID = np.arange(0.0, 1.0001, 0.05)
ASSAYS = ["ACE2_binding", "RBD_expression", "LY_CoV1404_escape"]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def load_dms():
    data = {s: [] for s in ("train", "valid", "test")}
    for split in data:
        with open(PREP / f"dms_v3_{split}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                data[split].append({
                    "assay": r["assay_name"], "target": r["target"],
                    "label": float(r["score_raw"]),
                    "raw": float(r["raw_esm_pllr"]), "dapt": float(r["dapt_pllr"]),
                })
    return data


def main():
    data = load_dms()
    # train-split z-stats
    tr_raw = np.array([r["raw"] for r in data["train"]])
    tr_dapt = np.array([r["dapt"] for r in data["train"]])
    mu_r, sd_r = tr_raw.mean(), tr_raw.std()
    mu_d, sd_d = tr_dapt.mean(), tr_dapt.std()

    def fused(r, w):
        return w * (r["raw"] - mu_r) / sd_r + (1 - w) * (r["dapt"] - mu_d) / sd_d

    def eval_rows(rows, w):
        """per-assay pooled + per-target Spearman of the fused score vs label."""
        out = {}
        for a in ASSAYS:
            sel = [r for r in rows if r["assay"] == a]
            pooled = spearman([fused(r, w) for r in sel], [r["label"] for r in sel])
            per_t = {}
            for t in sorted({r["target"] for r in sel}):
                st = [r for r in sel if r["target"] == t]
                per_t[t] = spearman([fused(r, w) for r in st], [r["label"] for r in st])
            out[a] = {"pooled": round(pooled, 4), "per_target": {k: round(v, 4) for k, v in per_t.items()}}
        return out

    singles = {
        "raw_only": {a: eval_rows(data["test"], 1.0)[a]["pooled"] for a in ASSAYS},
        "dapt_only": {a: eval_rows(data["test"], 0.0)[a]["pooled"] for a in ASSAYS},
    }
    print("test pooled Spearman — raw:", singles["raw_only"], "| dapt:", singles["dapt_only"])

    # w* per assay on VALID
    best_w = {}
    valid_curve = {}
    for a in ASSAYS:
        sel = [r for r in data["valid"] if r["assay"] == a]
        best = None
        curve = []
        for w in GRID:
            sp = spearman([fused(r, w) for r in sel], [r["label"] for r in sel])
            curve.append((round(float(w), 2), round(sp, 4)))
            if best is None or sp > best[1]:
                best = (float(w), sp)
        best_w[a] = {"w": round(best[0], 2), "valid_spearman": round(best[1], 4)}
        valid_curve[a] = curve
        print(f"valid: {a:20s} best w={best_w[a]['w']} (valid sp {best_w[a]['valid_spearman']})")

    test_wstar = eval_all = None
    def all_w_eval():
        res = {}
        for a in ASSAYS:
            res[a] = {"w_star": eval_rows(data["test"], best_w[a]["w"])[a],
                      "w_05": eval_rows(data["test"], 0.5)[a]}
        return res
    test_eval = all_w_eval()

    # G11 forecast-cohort probe (train_max < 1%)
    gain = {}
    with open(G11M) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            gain[r["mutation"]] = float(r["gain"])
    g11 = {}
    for mut, g in gain.items():
        g11[mut] = g
    pllr_g11 = {}
    with open(G11) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["assay_name"] == "ACE2_binding":
                pllr_g11[r["mutation"]] = (float(r["raw_esm_pllr"]), float(r["dapt_pllr"]))
    # forecast cohort = train_max < 1% (from merged table)
    cohort = []
    with open(G11M) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if float(r["train_max_freq"]) < 0.01 and r["mutation"] in pllr_g11:
                cohort.append(r["mutation"])
    def g11_corr(w):
        xs, ys = [], []
        for m in cohort:
            raw, dapt = pllr_g11[m]
            xs.append(w * (raw - mu_r) / sd_r + (1 - w) * (dapt - mu_d) / sd_d)
            ys.append(gain[m])
        return spearman(xs, ys)
    g11_res = {
        "n_cohort": len(cohort),
        "raw_only": round(g11_corr(1.0), 4), "dapt_only": round(g11_corr(0.0), 4),
        "w_05": round(g11_corr(0.5), 4),
        "best_w_grid": round(float(GRID[np.argmax([g11_corr(w) for w in GRID])]), 2),
    }
    print("\nG11 forecast cohort (n=%d) Spearman vs gain — raw %.3f | dapt %.3f | w=0.5 %.3f"
          % (g11_res["n_cohort"], g11_res["raw_only"], g11_res["dapt_only"], g11_res["w_05"]))

    results = {
        "protocol": "w* per assay chosen on VALID (grid 0.05); fused = w*z(raw)+(1-w)*z(dapt), z by train stats",
        "test_pooled_singles": singles,
        "best_w_per_assay": best_w,
        "test_with_w_star": {a: test_eval[a]["w_star"] for a in ASSAYS},
        "test_with_w_05": {a: test_eval[a]["w_05"] for a in ASSAYS},
        "g11_forecast_cohort": g11_res,
    }
    OUT.write_text(json.dumps(results, indent=1))
    print("\n== TEST with w* ==")
    for a in ASSAYS:
        r = test_eval[a]["w_star"]
        print(f"  {a:20s} pooled {r['pooled']} | per-target {r['per_target']}")
    print("\nwrote ->", OUT)

    # figure: valid curve per assay + test comparison bars
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for a in ASSAYS:
        w, sp = zip(*valid_curve[a])
        ax[0].plot(w, sp, marker=".", label=a)
    ax[0].set_xlabel("w (raw weight)")
    ax[0].set_ylabel("valid pooled Spearman")
    ax[0].set_title("P0-4: PLLR fusion valid curves")
    ax[0].legend()
    labels = ASSAYS
    x = np.arange(len(labels))
    ax[1].bar(x - 0.25, [singles["raw_only"][a] for a in labels], 0.2, label="raw")
    ax[1].bar(x, [singles["dapt_only"][a] for a in labels], 0.2, label="DAPT")
    ax[1].bar(x + 0.25, [test_eval[a]["w_star"]["pooled"] for a in labels], 0.2, label="fused w*")
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels, rotation=15, ha="right")
    ax[1].set_ylabel("test pooled Spearman")
    ax[1].set_title("P0-4: test zero-shot (w* from valid)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "output/p0_short_tasks/p0_pllr_fusion.png", dpi=150)
    print("figure ->", ROOT / "output/p0_short_tasks/p0_pllr_fusion.png")


if __name__ == "__main__":
    main()
