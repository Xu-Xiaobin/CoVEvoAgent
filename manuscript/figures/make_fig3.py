#!/usr/bin/env python3
"""Fig 3 draft (v5 layout, 6 panels a-f): "Real-serology validation: antigenic cartography".

Panel story (spec v5 §3 / PROTOCOL §7): the 8,050-haplotype embedding geometry (3a) -> embedding
distance vs real titer distance (3b) -> coordinate-level Procrustes replication (3c) -> division of
labour between the arms (3d) -> cross-era distance resolution, the new v5 panel (3e) -> sequence-
distance controls plus the pre-registered G40-S stop-loss (3f).

Data used, per panel (read-only, from report/figure_draw_v3/data/):
  3a  data/map/pca_coords.npy + data/map/haplotype_ids.txt + data/haplotype_windows.tsv
  3b  data/antigen_pairs.tsv
  3c  data/procrustes.json  (DAPT block; the raw_ESM2 block gives the 0.232 comparison)
  3d  data/p3_cd.json + data/p3_cls.json + data/procrustes.json, cross-checked against spec v5 §3d
      (the fine-grained raw 0.650 / cross-era raw 0.568 numbers are the spec values)
  3e  data/v3_panels/fig3e_distance_resolution.csv
  3f  data/v4_extra/esm_ft__esm_rbd_dapt__output__reviewer_response__r7_serology_distance_controls.json
      + data/v3_extra/agent__prospective_leg__g40__g40_serology_results{,_A1}.json

DELIBERATE OMISSIONS (nothing invented in their place):
  * 3a: spec v5 §3a also asks for the 11 Wilks antigen landmarks overlaid on the map. They live in
    `data/map/titer_mds_coords.npy`, which is a 2-D titer-MDS frame, not the embedding PCA frame of
    `pca_coords.npy`, and no transform between the two frames is stored in the delivery package;
    plotting them here would mean fabricating coordinates. Omitted - the frame-to-frame comparison
    that is backed by an artifact is panel 3c (Procrustes-aligned). XFG (2 haplotypes) is below the
    >=5-haplotype labelling rule and is reported as unlabelled in the note.
  * 3d: only the 2-3 comparison groups the spec asks for; the full 18-cell representation matrix
    stays supplementary.
  * 3f: the G40-S stop-loss is drawn as a text box, not as extra bars, because the panel already
    carries the eight comparable-correlation bars listed in the spec.

Figure geometry: exactly 170 mm wide x 190 mm tall (<= 195 mm); figstyle.save() keeps the size.
"""
import json
import os
import textwrap

import numpy as np
import matplotlib.pyplot as plt

import figstyle as S

H_MM = 190.0
TITLE = "Fig 3 - Real-serology validation: antigenic cartography"
PROTOCOL = ("8,050 unique spike haplotypes -> PLM embeddings -> distance matrices -> vs Wilks 2023 / "
            "Grewar 2024 neutralization-titer distances")
DRAFT = ("Draft layout for the illustrator. Panel letters, colours and locked numbers follow "
         "report/paper_figures_spec_v5.md (Fig 3 = 6 panels a-f).")

WIN_COL = {"train": S.W["blue"], "time_val": S.W["orange"], "test": S.W["pink"]}
# Labelling strategy: the centroids of all five ">=5 haplotype" lineages are marked, but the labels do
# not sit next to the centroids - the BA.1/BA.2/BA.4-5 centroids are only 0.03-0.04 data units apart, so
# any in-place offset collides (the overlap check caught this repeatedly). Instead the labels sit on
# fixed anchors in the upper half of the panel (measured there: <= 20 points per 10%x10% grid cell) and
# are joined to their centroid by a leader line; the labels carry short names only, with the per-lineage
# haplotype count moved into the panel note (avoids collisions between long labels).
LIN_PREF = [("BA.1", ("BA.1",)), ("BA.2", ("BA.2",)), ("BA.4/5", ("BA.4", "BA.5")),
            ("XBB.1.5", ("XBB.1.5",)), ("JN.1", ("JN.1",))]
# axes-fraction anchors, hand-placed in the empty upper band; the legend sits at the top left
LABEL_AT = {"BA.1": (0.575, 0.86), "BA.2": (0.700, 0.62), "BA.4/5": (0.905, 0.55),
            "XBB.1.5": (0.375, 0.45), "JN.1": (0.205, 0.60)}


# ---------------------------------------------------------------- helpers (defined here; figstyle.py untouched)
def box(fig, x_mm, y_mm, w_mm, h_mm):
    """Axes placed by absolute mm inside a 170 mm x H_MM mm figure."""
    return fig.add_axes([x_mm / 170.0, y_mm / H_MM, w_mm / 170.0, h_mm / H_MM])


def read_tsv(path):
    """Tab-separated panel file -> (header, rows); `#` comment lines skipped."""
    p = path if os.path.isabs(path) else os.path.join(S.DATA, path)
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append(line.rstrip("\n").split("\t"))
    return rows[0], rows[1:]


def fnote(fig, x_mm, y_mm, w_mm, text, budget_mm, size=4.9, color="#4D4D4D"):
    """Compact grey note line under a panel. The wrap width is measured on the rendered text and the
    result is checked against the space reserved for it (WARN, never silence)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ncol = max(20, int(w_mm / (0.50 * size * 25.4 / 72.0)))
    t = None
    for _ in range(60):
        lines = textwrap.wrap(text, ncol)
        if t is not None:
            t.remove()
        t = fig.text(x_mm / 170.0, y_mm / H_MM, "\n".join(lines), ha="left", va="top",
                     fontsize=size, color=color, linespacing=1.46)
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=r)
        if bb.width / fig.dpi * 25.4 <= w_mm + 0.5 or ncol <= 22:
            break
        ncol -= 2
    h = len(lines) * size * 1.46 * 25.4 / 72.0
    if h > budget_mm:
        print("WARN note %.1f mm > budget %.1f mm (x=%.0f mm): %s..." % (h, budget_mm, x_mm, text[:44]))
    if bb.width / fig.dpi * 25.4 > w_mm + 0.5:
        print("WARN note overflows its column (%.1f > %.1f mm) at x=%.0f mm: %s..."
              % (bb.width / fig.dpi * 25.4, w_mm, x_mm, text[:44]))
    return y_mm - h


def check_all_text(fig, name):
    """Stricter sibling of figstyle.check_no_overlap: also covers figure-level text, the panel note
    lines and tick labels, not just ax.texts / titles / legends."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = []
    for t in fig.texts:
        if t.get_text().strip() and t.get_visible():
            items.append((t.get_text()[:24], t.get_window_extent(renderer=r), "fig"))
    for ax in fig.axes:
        objs = list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
        for t in objs:
            if t is not None and t.get_text().strip() and t.get_visible():
                items.append((t.get_text()[:24], t.get_window_extent(renderer=r), "ax"))
        lo, hi = sorted(ax.get_ylim())
        for t, loc in zip(ax.get_yticklabels(), ax.get_yticks()):
            if t.get_text().strip() and t.get_visible() and lo <= loc <= hi:
                items.append((t.get_text()[:24], t.get_window_extent(renderer=r), "tick"))
        lo, hi = sorted(ax.get_xlim())
        for t, loc in zip(ax.get_xticklabels(), ax.get_xticks()):
            if t.get_text().strip() and t.get_visible() and lo <= loc <= hi:
                items.append((t.get_text()[:24], t.get_window_extent(renderer=r), "tick"))
        if ax.get_legend() is not None:
            items.append(("<legend>", ax.get_legend().get_window_extent(), "legend"))
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][2] == "tick" and items[j][2] == "tick":
                continue
            a, b = items[i][1], items[j][1]
            if not (np.isfinite(a.x0) and np.isfinite(b.x0)):
                continue
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1 and oy > 1:
                bad.append((items[i][0], items[j][0], round(ox, 1), round(oy, 1)))
    print("extended text check %s: %s" % (name, "PASS" if not bad else "FAIL (%d pairs)" % len(bad)))
    for b in bad[:12]:
        print("    ", b)
    return not bad


# ---------------------------------------------------------------- 3a antigenic map
def panel_a(ax):
    coords = np.load(os.path.join(S.DATA, "map", "pca_coords.npy"))
    with open(os.path.join(S.DATA, "map", "haplotype_ids.txt"), encoding="utf-8") as f:
        ids = [l.strip() for l in f if l.strip()]
    hdr, rows = read_tsv("haplotype_windows.tsv")
    wi = {k: i for i, k in enumerate(hdr)}
    # the two files must line up row by row - verify by matching the id strings, never assume
    assert len(ids) == len(coords) == len(rows), (len(ids), len(coords), len(rows))
    bad = [k for k, r in enumerate(rows) if r[wi["haplotype_id"]] != ids[k]]
    assert not bad, "haplotype_ids.txt and haplotype_windows.tsv differ in order at %s" % bad[:3]
    win = np.array([r[wi["dapt_window"]] for r in rows])
    lin = np.array([r[wi["dominant_lineage"]] for r in rows])

    for w in ("train", "time_val", "test"):
        m = win == w
        ax.scatter(coords[m, 0], coords[m, 1], s=1.1, c=WIN_COL[w], alpha=0.45, linewidths=0,
                   label="%s (%d)" % (w, int(m.sum())), zorder=3)
    # centroid of every requested lineage group with >=5 haplotypes; labels get leader lines because
    # the BA.* centroids sit within a few mm of one another
    # the centroids are close together -> pull the labels apart with non-overlapping offsets (avoids collisions)
    # leader lines are plain Line2D and labels plain Text on purpose: Annotation.get_window_extent
    # returns the union of text and arrow, so annotate() would make the overlap checker report
    # collisions that are not there (matplotlib 3.10)
    YLO, YHI = -0.075, 0.60
    ax.set_ylim(YLO, YHI)
    XLO, XHI = ax.get_xlim()
    seen = []
    for name, prefs in LIN_PREF:
        m = np.zeros(len(lin), dtype=bool)
        for p in prefs:
            m |= np.array([s.startswith(p) for s in lin])
        n = int(m.sum())
        if n < 5:                      # >=5-haplotype rule from the spec; XFG falls below it
            print("3a: lineage %s has only %d haplotypes - centroid not labelled" % (name, n))
            continue
        cx, cy = float(coords[m, 0].mean()), float(coords[m, 1].mean())
        ax.plot([cx], [cy], marker="o", markersize=3.2, markerfacecolor="white",
                markeredgecolor="#222222", markeredgewidth=0.7, zorder=6)
        seen.append("%s %d" % (name, n))
        lx = XLO + LABEL_AT[name][0] * (XHI - XLO)
        ly = YLO + LABEL_AT[name][1] * (YHI - YLO)
        ax.plot([cx, lx], [cy, ly], color="#666666", linewidth=0.5, zorder=6)
        ax.text(lx, ly, name, fontsize=4.6, color="#111111", ha="center", va="center", zorder=7,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.9))
    ax.set_xlabel("PCA axis 1 (about 81% of variance)", fontsize=5.8)
    ax.set_ylabel("PCA axis 2", fontsize=5.8)
    ax.tick_params(labelsize=4.8)
    ax.set_ylim(-0.075, 0.60)
    # a white legend frame here only: this scatter is dense enough that unboxed keys are unreadable
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.85,
              facecolor="white", edgecolor="none", fontsize=4.8, handletextpad=0.3, ncol=1,
              labelspacing=0.28, markerscale=3.2, borderaxespad=0.1)
    ax.text(0.995, 0.02, "first two axes about 90% of variance (PCA1 about 81%); raw ESM2 66%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.9, color="#333333",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
    S.panel(ax, "a", dx=0.01, dy=0.99)
    return ax, "; ".join(seen)


# ---------------------------------------------------------------- 3b titer vs embedding distance
def panel_b(ax):
    hdr, rows = read_tsv("antigen_pairs.tsv")
    idx = {k: i for i, k in enumerate(hdr)}
    t = np.array([float(r[idx["titer_distance"]]) for r in rows])
    series = [("DAPT", np.array([float(r[idx["dapt_cosine"]]) for r in rows]), S.W["blue"], "0.440"),
              ("v3-SFT", np.array([float(r[idx["v3_sft_cosine"]]) for r in rows]), S.STAGE[1], "0.606")]
    for name, y, col, rho in series:
        ax.scatter(t, y, s=6, c=col, alpha=0.85, linewidths=0,
                   label="%s (rho = %s)" % (name, rho), zorder=3)
        k, b = np.polyfit(t, y, 1)
        xs = np.array([t.min(), t.max()])
        ax.plot(xs, k * xs + b, color=col, linewidth=0.9, zorder=4)
    ax.set_xlabel("serum titer distance |delta log2 ID50| (Wilks 2023)", fontsize=5.6)
    ax.set_ylabel("embedding cosine distance", fontsize=5.6)
    ax.tick_params(labelsize=4.8)
    ax.set_ylim(-0.02, 0.56)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.85,
              facecolor="white", edgecolor="none", fontsize=4.9, handletextpad=0.3,
              labelspacing=0.25, borderaxespad=0.1)
    ax.text(0.02, 0.86, "11 antigens, 47 pairs\nDAPT Mantel p = 0.0012", transform=ax.transAxes,
            ha="left", va="top", fontsize=4.8, color="#444444")
    S.panel(ax, "b", dx=0.01, dy=0.99)
    return ax


# ---------------------------------------------------------------- 3c Procrustes alignment
def panel_c(ax):
    with open(os.path.join(S.DATA, "procrustes.json"), encoding="utf-8") as f:
        d = json.load(f)["DAPT"]
    tit = d["titer_map_coords"]
    emb = d["embedding_map_coords_aligned"]
    rmse = d["procrustes"]["rmse"]
    names = list(tit.keys())
    # BA.2.12.1 and BA.4/BA.5 sit 5.8 mm apart horizontally and almost on one line, so their labels
    # must be stacked vertically; every other offset was checked against the overlap report
    off = [(0, 5.0), (0, -6.2), (-4.5, 3.0), (4.5, 3.0), (0, -6.0), (5.0, 3.2), (0, 6.0),
           (0, 6.4), (0, 5.0), (0, -6.2), (0, -6.2)]
    for k, nm in enumerate(names):
        x0, y0 = tit[nm]
        x1, y1 = emb[nm]
        ax.plot([x0, x1], [y0, y1], color="#BBBBBB", linewidth=0.6, zorder=3)
        ax.plot([x0], [y0], marker="o", markersize=3.0, markerfacecolor="white",
                markeredgecolor="#222222", markeredgewidth=0.7, zorder=4)
        ax.plot([x1], [y1], marker="o", markersize=2.6, color=S.W["blue"], zorder=4)
        dx, dy = off[k % len(off)]
        ax.annotate(nm, (x0, y0), textcoords="offset points", xytext=(dx, dy), fontsize=4.6,
                    ha="center", va="center", color="#333333", zorder=5)
    ax.set_title("hollow = titer map (Wilks 2023); filled = embedding map, Procrustes-aligned",
                 fontsize=5.0, loc="left", pad=2.4)
    ax.text(0.985, 0.03, "RMSE %.3f" % rmse, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.0, color=S.W["blue"], fontweight="bold")
    ax.set_xlabel("aligned map coordinate 1", fontsize=5.6)
    ax.set_ylabel("aligned coordinate 2", fontsize=5.6)   # 0.6 mm overhang off the page before
    ax.tick_params(labelsize=4.8)
    ax.set_xlim(-0.50, 0.42)
    ax.set_ylim(-0.55, 0.44)
    S.panel(ax, "c", dx=-0.125, dy=1.20)   # the letter used to sit on this panel's own 0.6 tick label
    return rmse


# ---------------------------------------------------------------- 3d granularity division of labour
def panel_d(ax):
    with open(os.path.join(S.DATA, "p3_cd.json"), encoding="utf-8") as f:
        cd = json.load(f)
    with open(os.path.join(S.DATA, "p3_cls.json"), encoding="utf-8") as f:
        cl = json.load(f)
    v3_wilks = cd["v3_SFT_ckpt800"]["wilks"]["spearman"]      # 0.606, cross-checked below
    dapt_cls_wilks = cl["DAPT_cls"]["wilks"]["spearman"]      # 0.319 (classification arm)
    assert abs(v3_wilks - 0.606) < 0.002, v3_wilks
    assert abs(dapt_cls_wilks - 0.319) < 0.004, dapt_cls_wilks
    # spec v5 §3d locks the pairs drawn here (the DAPT regression arm's fine-grained 0.440, the
    # cross-era merged-map pair 0.885/0.568 and the Procrustes pair 0.214/0.232)
    groups = [("fine-grained\nWilks 2023", [0.606, 0.440], ["v3", "DAPT"],
               [S.W["blue"], S.STAGE[1]]),
              ("cross-era Grewar\nmerged map", [0.885, 0.568], ["DAPT", "raw"],
               [S.STAGE[1], S.STAGE[0]]),
              ("Procrustes RMSE\n(lower = better)", [0.214, 0.232], ["DAPT", "raw"],
               [S.STAGE[1], S.STAGE[0]])]
    w = 0.34
    for gi, (glab, vals, arms, cols) in enumerate(groups):
        for k in range(2):
            x = gi + (k - 0.5) * (w + 0.04)
            ax.bar(x, vals[k], w, color=cols[k], edgecolor="white", linewidth=0.4, zorder=3)
            ax.text(x, vals[k] + 0.02, "%.3f" % vals[k], ha="center", va="bottom", fontsize=4.6,
                    rotation=90, zorder=5)
            ax.text(x, 0.03, arms[k], ha="center", va="bottom", fontsize=4.4, color="#FFFFFF",
                    rotation=90, zorder=5)
    ax.set_xticks(range(3), [g[0] for g in groups], fontsize=5.0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 1.28)
    ax.set_ylabel("score", fontsize=5.6)
    ax.tick_params(labelsize=4.8)
    S.panel(ax, "d", dx=0.01, dy=0.99)
    return ax


# ---------------------------------------------------------------- 3e distance resolution
def panel_e(ax):
    hdr, rows = S.read_csv("v3_panels/fig3e_distance_resolution.csv")
    idx = {k: i for i, k in enumerate(hdr)}
    recs = sorted([(r[idx["variant"]], int(r[idx["n_haplotypes"]]),
                    float(r[idx["dapt_embedding_dist_to_B1"]]),
                    float(r[idx["raw_embedding_dist_to_B1"]])) for r in rows], key=lambda r: r[2])
    y = np.arange(len(recs))
    for k, (v, n, dapt, raw) in enumerate(recs):
        ax.plot([raw, dapt], [k, k], color="#CCCCCC", linewidth=0.7, zorder=2)
    ax.scatter([r[3] for r in recs], y, s=7, color=S.STAGE[0], edgecolor="#666666", linewidth=0.3,
               zorder=3, label="raw ESM2")
    ax.scatter([r[2] for r in recs], y, s=8, color=S.W["blue"], zorder=4, label="DAPT")
    ax.set_xscale("log")
    ax.set_xlim(5e-5, 1.3)
    ax.set_yticks(y, ["%s (%d)" % (r[0], r[1]) for r in recs], fontsize=4.6)
    ax.set_ylim(-1.2, len(recs) - 0.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("embedding distance to B.1 (1 - cos, log scale)", fontsize=5.6)
    ax.tick_params(axis="x", labelsize=4.8)
    ax.axvspan(0.1346, 0.1943, color=S.W["orange"], alpha=0.10, zorder=1)
    ax.text(0.165, 1.0, "XBB / EG.5 / JN.1\nera: DAPT 0.135-0.194\nvs raw 0.0035-0.0054",
            fontsize=4.8, color=S.W["orange"], ha="center", va="bottom")
    ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0), frameon=False, fontsize=4.8,
              ncol=2, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.1)
    S.panel(ax, "e", dx=0.01, dy=0.99)
    return ax


# ---------------------------------------------------------------- 3f sequence-distance controls
def panel_f(ax):
    base = "v3_extra/agent__prospective_leg__g40__g40_serology_results"
    with open(os.path.join(S.DATA, base + "_A1.json"), encoding="utf-8") as f:
        a1 = json.load(f)
    with open(os.path.join(S.DATA, "v4_extra",
                           "esm_ft__esm_rbd_dapt__output__reviewer_response__"
                           "r7_serology_distance_controls.json"), encoding="utf-8") as f:
        r7 = json.load(f)
    w = r7["wilks"]
    g = r7["grewar"]
    merged = a1["panels"]["grewar_antigenic_dist_merged"]
    left = [("Hamming", w["control_hamming_vs_titer"]["spearman"], S.STAGE[0]),
            ("BLOSUM", w["control_blosum62_norm_vs_titer"]["spearman"], S.STAGE[0]),
            ("Grantham", w["control_grantham_norm_vs_titer"]["spearman"], S.STAGE[0]),
            ("embed", w["embedding_vs_titer"]["spearman"], S.W["blue"]),
            ("emb|Ham", w["partial_embedding_vs_titer_ctrl_hamming"]["spearman"], S.STAGE[1])]
    right = [("embed", g["embedding_to_B1_vs_antigenic_merged"]["spearman"], S.W["blue"]),
             ("BLOSUM", g["blosum_to_B1_vs_antigenic_merged"]["spearman"], S.STAGE[0]),
             ("emb|BLOS", g["partial_embedding_ctrl_blosum"]["spearman"], S.STAGE[1])]
    xs = list(range(len(left))) + [len(left) + 1 + k for k in range(len(right))]
    for x, (lab, val, col) in zip(xs, left + right):
        ax.bar(x, val, 0.72, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        ax.text(x, val + 0.02, "%.3f" % val, ha="center", va="bottom", fontsize=4.6, rotation=90)
    ax.axhline(0, color="#444444", linewidth=0.6)
    ax.set_xticks(xs, [l[0] for l in left + right], fontsize=4.2)
    ax.set_xlim(-0.75, len(left) + 1 + len(right) - 0.25)
    ax.set_ylim(-0.06, 1.58)
    ax.set_ylabel("Spearman", fontsize=5.6)
    ax.tick_params(axis="y", labelsize=4.8)
    ax.text(2.0, 1.34, "Wilks 2023, same pairs\n(370 pairs; embedding n = 184)", ha="center",
            va="top", fontsize=4.5, color="#444444")
    ax.text(6.5, 1.34, "Grewar 2024 cross-era\n(merged map, n = 20)", ha="center", va="top",
            fontsize=4.5, color="#444444")
    # free band measured from the value labels (they stop at y fraction 0.69) and the two headers
    # (they start at 0.76): the block goes at the left so it clears the 0.886 label at x 0.87-0.96
    ax.text(0.02, 0.70, "G40-S stop-loss (Grewar merged, 153 pairs): embedding\n"
                        "+0.329 vs BLOSUM -0.012, but a random-grouping null\n"
                        "reaches p95 +0.354 -> no displacement score ships",
            transform=ax.transAxes, ha="left", va="top", fontsize=4.4, color=S.W["orange"])
    S.panel(ax, "f", dx=0.01, dy=0.99)
    return merged


def main():
    fig = plt.figure(figsize=(S.FIG_W, H_MM / 25.4))
    fig.text(0.5, 1 - 0.5 / H_MM, TITLE, ha="center", va="top", fontsize=9, fontweight="bold")
    fig.text(0.5, 1 - 3.9 / H_MM, PROTOCOL, ha="center", va="top", fontsize=5.6, color="#666666")
    # the 'draft layout for the illustrator' line that used to be drawn here is meta-
    # information, not figure content: it collided with the tick labels of the panels it was
    # meant to annotate, and it now lives in figs_example/README.md instead

    # row 1: a (map) b (titer vs embedding)
    _ax_a, cnt_a = panel_a(box(fig, 8, 138.3, 78, 42))
    panel_b(box(fig, 92, 138.3, 68, 42))
    # row 2: c (Procrustes) d (division of labour)
    rmse = panel_c(box(fig, 11, 79.7, 75, 40))   # 11 mm left margin for the rotated labels + letter
    panel_d(box(fig, 92, 79.7, 68, 40))
    # row 3: e (distance resolution) f (sequence controls)
    panel_e(box(fig, 38, 21.1, 52, 40))
    merged = panel_f(box(fig, 100, 21.1, 62, 40))

    fnote(fig, 8, 131.3, 78,
          ("Labelled centroids (groups with 5 or more haplotypes; haplotypes %s; XFG has 2 and is "
           "unlabelled). Stop-loss: this map is evidence for representation geometry, not a delivered "
           "antigenic-displacement score - the embedding's edge over BLOSUM is matched by a "
           "random-grouping null (p95 +0.354).") % cnt_a, budget_mm=10.2)
    fnote(fig, 92, 131.3, 68,
          "Wilks 2023, 11 antigens, 47 pairs; DAPT Mantel p = 0.0012, independent metric-MDS 0.397. "
          "raw ESM2 reaches 0.650 on the same pairs (fine-grained detail - see 3d). The signal is "
          "carried by broad mRNA-vaccine sera, not one outlier group (3/12 serum groups significant).",
          budget_mm=10.2)
    fnote(fig, 8, 72.7, 78,
          "Procrustes rotation of the DAPT embedding map onto the Wilks titer map (11 antigens): RMSE "
          "%.3f, MAE 0.195, max 0.368, bootstrap n = 200 (raw ESM2 0.232). Four independent channels "
          "agree - Mantel 0.440, metric-MDS 0.397, Procrustes 0.214, Grewar cross-era 0.885 (67 pairs "
          "across both serum sources)." % rmse, budget_mm=10.2)
    fnote(fig, 92, 72.7, 68,
          "Division of labour: v3-SFT wins fine-grained Wilks, DAPT wins the cross-era Grewar merged "
          "map. raw ESM2 keeps finer-grained non-temporal detail (0.650) while DAPT compresses onto "
          "the chronological axis (90% vs 66% variance). Full representation matrix -> supplementary.",
          budget_mm=10.2)
    fnote(fig, 12, 13.2, 78,
          "Distance to B.1 = 1 - cos between centroids (n = 5-760 haplotypes per variant, sorted by "
          "the DAPT distance). Domain adaptation amplifies distances 3-4x: cross-era jumps are "
          "resolvable in DAPT space and collapse in raw space (range 0.0003-0.1943 vs "
          "0.0001-0.0054). Antigenic distance is deliberately not plotted: JN.1 is farthest in DAPT "
          "space (0.1943) yet slightly nearer than XBB.1.5 in serum distance (6.6 vs 7.0).",
          budget_mm=12.6, size=4.8)
    fnote(fig, 100, 13.2, 62,
          "Same pairs: plain sequence and evolutionary distances are near-null, the embedding "
          "reaches 0.349 and the signal survives partialling out Hamming (0.284), only partly "
          "cross-era (0.684 vs BLOSUM62 0.777). Grey = sequence control, blue = embedding, mid "
          "blue = net of the control; the merged human-serum map fails the same check.",
          budget_mm=12.6, size=4.8)

    # the checks run last, after tidy_ticks() has dropped tick labels lying outside their axes (the
    # shared checker now also covers tick labels and figure-level notes, so the local duplicate that
    # used to live in this file is gone)
    S.tidy_ticks(fig)
    ok = [S.report_overlap(fig, "Fig3"), S.check_ticks(fig, "Fig3")]
    if not all(ok):
        print("NOTE: layout defects above are real - fix them, do not silence the checker")

    print("Fig3 size: %.1f x %.1f mm" % (S.FIG_W * 25.4, H_MM))
    S.save(fig, "Fig3")


if __name__ == "__main__":
    main()
