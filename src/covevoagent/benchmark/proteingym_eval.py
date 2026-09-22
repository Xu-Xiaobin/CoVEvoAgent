#!/usr/bin/env python
"""P0-3 eval — Spearman of raw-ESM2 / DAPT PLLR vs DMS_score per ProteinGym
SARS-CoV-2 assay. Outputs -> output/p0_short_tasks/proteingym/eval.json +
report/figures/p0_proteingym.png
"""
import csv
import json
from pathlib import Path

import numpy as np
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
PG = Path((str(paths.data_dir() / "benchmark") + '/proteingym/DMS_ProteinGym_substitutions'))
OUT = ROOT / "output/p0_short_tasks/proteingym"
FIGS = paths.output_dir() / "figures"
ASSAYS = [
    ("binding", "SPIKE_SARS2_Starr_2020_binding.csv", "Spike RBD ACE2 binding (Starr 2020)"),
    ("expression", "SPIKE_SARS2_Starr_2020_expression.csv", "Spike RBD expression (Starr 2020)"),
    ("mpro", "R1AB_SARS2_Flynn_2022.csv", "Mpro nsp5 (Flynn 2022, off-domain)"),
]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    results = {}
    data = []
    for key, fname, label in ASSAYS:
        pllr = {}
        with open(OUT / f"score_{key}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                pllr[r["mutant"]] = (float(r["raw_pllr"]), float(r["dapt_pllr"]))
        y, raw, dapt, ybin = [], [], [], []
        with open(PG / fname) as fh:
            for r in csv.DictReader(fh):
                if r["mutant"] not in pllr:
                    continue
                y.append(float(r["DMS_score"]))
                raw.append(pllr[r["mutant"]][0])
                dapt.append(pllr[r["mutant"]][1])
                ybin.append(int(r["DMS_score_bin"]))
        res = {
            "n": len(y),
            "raw_spearman": round(spearman(raw, y), 4),
            "dapt_spearman": round(spearman(dapt, y), 4),
            "raw_spearman_bin": round(spearman(raw, ybin), 4),
            "dapt_spearman_bin": round(spearman(dapt, ybin), 4),
        }
        results[key] = {"label": label, **res}
        data.append((key, label, np.array(y), np.array(raw), np.array(dapt)))
        print(f"{key:12s} n={res['n']:5d}  raw {res['raw_spearman']:+.3f}  "
              f"dapt {res['dapt_spearman']:+.3f}  (bin: raw {res['raw_spearman_bin']:+.3f} "
              f"dapt {res['dapt_spearman_bin']:+.3f})")
    (OUT / "eval.json").write_text(json.dumps(results, indent=1))
    print("wrote ->", OUT / "eval.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for col, (key, label, y, raw, dapt) in enumerate(data):
        for row, (s, name) in enumerate(((raw, "raw ESM2 PLLR"), (dapt, "DAPT PLLR"))):
            ax = axes[row, col]
            ax.scatter(s, y, s=6, alpha=0.15, c="#c0392b" if row else "#2471a3")
            rho = spearman(s, y)
            ax.set_title(f"{label}\n{name}: $\\rho$={rho:+.3f}")
            ax.set_xlabel("PLLR" if row == 1 else "")
            if col == 0:
                ax.set_ylabel("DMS_score")
    fig.tight_layout()
    fig.savefig(FIGS / "p0_proteingym.png", dpi=150)
    print("figure ->", FIGS / "p0_proteingym.png")


if __name__ == "__main__":
    main()
