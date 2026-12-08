#!/usr/bin/env python
"""Step 8b support distribution figure (branch-support distribution, honest-limitation (a))."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import Phylo
from covevoagent import paths

WORK = Path((str(paths.cache_dir() / "data_processing") + '/step8b_phylogeny_nuc/work'))
OUT = paths.output_dir() / "figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.family": "sans-serif", "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200,
})

def main():
    t = Phylo.read(WORK / "step8b_full_tree.treefile", "newick")
    sh, uf = [], []
    for n in t.get_nonterminals():
        lab = (n.name or "").strip()
        if "/" in lab:
            a, b = lab.split("/")
            try:
                sh.append(float(a))
                uf.append(float(b))
            except ValueError:
                continue
    sh, uf = np.array(sh), np.array(uf)
    print(f"internal nodes: {len(t.get_nonterminals())}; parsed SH-aLRT {len(sh)}, UFBoot {len(uf)}")
    print(f"SH-aLRT median {np.median(sh):.1f}, >=80 {np.mean(sh>=80)*100:.1f}%")
    print(f"UFBoot median {np.median(uf):.1f}, >=80 {np.mean(uf>=80)*100:.1f}%, >=95 {np.mean(uf>=95)*100:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, vals, color, name in [
        (axes[0], uf, BLUE, "UFBoot (ultrafast bootstrap)"),
        (axes[1], sh, ORANGE, "SH-aLRT"),
    ]:
        ax.hist(vals, bins=40, range=(0, 100), color=color, alpha=0.85, edgecolor=SURF, linewidth=0.4)
        ax.axvline(80, color="#0b0b0b", lw=1.1, ls="--")
        ax.text(80, ax.get_ylim()[1] * 0.92, " 80", fontsize=8, color=INK)
        ax.set_xlabel("support value")
        ax.set_ylabel("internal nodes")
        ax.set_title(f"{name}\nmedian {np.median(vals):.0f} · ≥80 {np.mean(vals>=80)*100:.1f}%", fontsize=10)
    fig.suptitle("Step 8b — Branch support is low: Spike nuc is conserved, branches short", y=1.0,
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "step8b_support_distribution.png")
    print("saved ->", OUT / "step8b_support_distribution.png")

if __name__ == "__main__":
    main()
