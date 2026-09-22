#!/usr/bin/env python
"""Evaluate zero-shot raw-ESM2 site-PLLR against escape_mean on the other-virus
DMS (per virus x target Spearman + pooled). Outputs:
  output/other_virus/zero_shot_eval.json
  report/figures/paper_fig_other_virus.png
"""
import csv
import json
from pathlib import Path

import numpy as np
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
PREP = ROOT / "prepared/other_virus"
OUT = ROOT / "output/other_virus"
FIGS = paths.output_dir() / "figures"
VIRUS_LABEL = {"rabies": "Rabies G", "lassa": "Lassa GPC", "h3": "H3N2 HA"}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    results = {}
    per_target_rows = []
    for virus in ("rabies", "lassa", "h3"):
        pllr = {}
        with open(OUT / f"pllr_{virus}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                pllr[(r["mutant_sequence"], int(r["seq_index"]))] = float(r["pllr"])
        rows = []
        with open(PREP / f"{virus}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                key = (r["mutant_sequence"], int(r["seq_index"]))
                if key not in pllr:
                    continue
                rows.append((r["target"], float(r["escape_mean"]), pllr[key]))
        targets = sorted({t for t, _, _ in rows})
        per_target = {}
        for t in targets:
            sel = [(y, p) for tt, y, p in rows if tt == t]
            per_target[t] = round(spearman([y for y, _ in sel], [p for _, p in sel]), 4)
        all_y = [y for _, y, _ in rows]
        all_p = [p for _, _, p in rows]
        pooled = spearman(all_y, all_p)
        results[virus] = {"n_rows": len(rows), "n_targets": len(targets),
                          "pooled_spearman": round(pooled, 4),
                          "per_target": per_target}
        for t in targets:
            per_target_rows.append((VIRUS_LABEL[virus], t, per_target[t]))
        print(f"{virus}: pooled {pooled:+.3f} | per-target mean "
              f"{np.mean(list(per_target.values())):+.3f} | targets {len(targets)}")
        for t in targets:
            print(f"    {t:32s} {per_target[t]:+.3f}")
    (OUT / "zero_shot_eval.json").write_text(json.dumps(results, indent=1))

    # figure: per-target Spearman beeswarm by virus + pooled markers
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    import random
    rng = random.Random(0)
    for i, virus in enumerate(("rabies", "lassa", "h3")):
        vals = list(results[virus]["per_target"].values())
        x = i + np.array([rng.uniform(-0.08, 0.08) for _ in vals])
        ax.plot(x, vals, "o", ms=5, alpha=0.7, label=VIRUS_LABEL[virus])
        mean = np.mean(vals)
        ax.plot([i - 0.2, i + 0.2], [mean, mean], lw=2, color="k")
        ax.text(i + 0.22, mean, f"mean {mean:+.2f}", fontsize=8, va="center")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([VIRUS_LABEL[v] for v in ("rabies", "lassa", "h3")])
    ax.set_ylabel("Spearman (escape_mean vs raw-ESM2 site PLLR)")
    ax.set_title("Zero-shot escape prediction on three non-SARS viruses (full data, no DAPT, no SFT)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "paper_fig_other_virus.png", dpi=150)
    print("wrote ->", OUT / "zero_shot_eval.json", "and figure")


if __name__ == "__main__":
    main()
