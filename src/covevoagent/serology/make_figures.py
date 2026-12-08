#!/usr/bin/env python
"""G23 figures for the report (dataviz-validated palette, light mode).

4 figures -> report/figures/:
  1. g23_p0_pearson_transforms.png  — Pearson across distance transforms (DAPT/raw)
  2. g23_p1a_procrustes_maps.png     — Procrustes-aligned embedding vs titer maps
  3. g23_p1b_forecast.png            — mutation-vector forecast: magnitude + direction
  4. g23_p2_titers_spearman.png      — Grewar antigenic distance vs embedding distance
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
OUT = paths.output_dir() / "figures"
OUT.mkdir(parents=True, exist_ok=True)
V2 = ROOT / "output/antigenic_cartography_v2"

# ---- palette (light mode) ----
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"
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
    # ---- data ----
    P0 = json.load(open(V2 / "g23_p0_metric_optimization.json"))
    P1A = json.load(open(V2 / "g23_p1a_racmacs.json"))
    P1B = json.load(open(V2 / "g23_p1b_direction.json"))
    P2 = json.load(open(V2 / "g23_p2_titers.json"))

    TRANSFORM_ORDER = ["raw", "sqrt", "log", "square", "cube"]
    TRANSFORM_LABEL = {"raw": "raw", "sqrt": "sqrt", "log": "log", "square": "square", "cube": "cube"}

    # ---- Fig 1: Pearson across transforms ----
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    x = np.arange(len(TRANSFORM_ORDER))
    w = 0.36
    for model, color, dx in [("DAPT", BLUE, -w / 2), ("raw_ESM2", ORANGE, w / 2)]:
        vals = [P0[model]["transforms"][t] for t in TRANSFORM_ORDER]
        bars = ax.bar(x + dx, vals, w, color=color, label=model)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.axhline(0, color="#c3c2b7", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([TRANSFORM_LABEL[t] for t in TRANSFORM_ORDER])
    ax.set_ylabel("Pearson r (embedding vs titer distance)")
    ax.set_ylim(0, 0.75)
    ax.set_title("P0 — Distance-scale nonlinearity")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.annotate("DAPT: log lifts +0.14\n(raw is already linear)", xy=(2, 0.50), xytext=(2.35, 0.60),
                fontsize=8, color=INK2, arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
    fig.tight_layout()
    fig.savefig(OUT / "g23_p0_pearson_transforms.png")
    plt.close(fig)

    # ---- Fig 2: Procrustes-aligned maps ----
    def ordered_names(model):
        return list(P1A[model]["titer_map_coords"].keys())

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, (model, title) in zip(axes, [("DAPT", "DAPT"), ("raw_ESM2", "raw ESM2")]):
        names = ordered_names(model)
        titer = np.array([P1A[model]["titer_map_coords"][n] for n in names])
        emb = np.array([P1A[model]["embedding_map_coords_aligned"][n] for n in names])
        rmse = P1A[model]["procrustes"]["rmse"]
        for i, n in enumerate(names):
            ax.plot([titer[i, 0], emb[i, 0]], [titer[i, 1], emb[i, 1]], color=GRID, lw=0.8, zorder=1)
        ax.scatter(titer[:, 0], titer[:, 1], s=42, color=BLUE, edgecolors=SURF, linewidths=0.6, zorder=2, label="titer map (Grewar/Wilks MDS)" if model == "DAPT" else None)
        ax.scatter(emb[:, 0], emb[:, 1], s=30, marker="^", color=ORANGE, edgecolors=SURF, linewidths=0.6, zorder=2, label="embedding map (Procrustes-aligned)")
        for i, n in enumerate(names):
            ax.annotate(n, (emb[i, 0], emb[i, 1]), textcoords="offset points", xytext=(4, 3),
                        fontsize=6.5, color=INK2)
        ax.set_title(f"{title} — Procrustes RMSE {rmse:.3f}")
        ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
        ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("P1a — Coordinate-level alignment of embedding map to serological map", y=1.0, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "g23_p1a_procrustes_maps.png")
    plt.close(fig)

    # ---- Fig 3: forecast magnitude + direction ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    variants = list(P1B["DAPT"].keys())
    x = np.arange(len(variants))
    for ax, (model, color) in zip(axes, [("DAPT", BLUE), ("raw_ESM2", ORANGE)]):
        actual = np.array([P1B[model][v]["actual_disp_norm"] for v in variants])
        pred = np.array([P1B[model][v]["pred_disp_norm"] for v in variants])
        w = 0.36
        ax.bar(x - w / 2, actual, w, color=color, label="actual (WT→variant)")
        ax.bar(x + w / 2, pred, w, color=color, alpha=0.45, label="predicted (Σ mutation deltas)")
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("|displacement| in embedding space")
        ax.set_title(f"{model}")
        ax.legend(fontsize=7.5)
        ax.set_ylim(0, 5.0)
    axes[0].set_title("DAPT — magnitude forecast, overshoot ~10%")
    axes[1].set_title("raw ESM2 — overshoot 60–80%")
    fig.suptitle("P1b — Mutation-vector forecast of test-era variant positions", y=1.0, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "g23_p1b_forecast.png")
    plt.close(fig)

    # ---- Fig 4: Grewar antigenic distance vs embedding distance ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, (model, color) in zip(axes, [("DAPT", BLUE), ("raw_ESM2", ORANGE)]):
        rows = [r for r in P2[model]["rows"] if r["antigenic_dist_merged"] is not None]
        xv = np.array([r["antigenic_dist_merged"] for r in rows])
        yv = np.array([r["embedding_dist_to_B1"] for r in rows])
        rho, p = spearmanr(xv, yv)
        ax.scatter(xv, yv, s=42, color=color, edgecolors=SURF, linewidths=0.6, zorder=2)
        for r in rows:
            ax.annotate(r["variant"], (r["antigenic_dist_merged"], r["embedding_dist_to_B1"]),
                        textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=INK2)
        # simple linear fit line
        b, a = np.polyfit(xv, yv, 1)
        xs = np.linspace(xv.min() - 0.2, xv.max() + 0.2, 50)
        ax.plot(xs, a + b * xs, color=color, lw=1.4, alpha=0.7, ls="--")
        ax.set_xlabel("antigenic distance to D614G (Grewar 2024, merged map)")
        ax.set_ylabel("embedding distance to B.1 (D614G)")
        ax.set_title(f"{model} — Spearman {rho:.3f} (n={len(rows)}, p={p:.1e})")
    fig.suptitle("P2 — XBB/JN.1-era validation: DAPT reproduces cross-era antigenic jumps", y=1.0, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "g23_p2_titers_spearman.png")
    plt.close(fig)

    print("figures saved ->", OUT)

if __name__ == "__main__":
    main()
