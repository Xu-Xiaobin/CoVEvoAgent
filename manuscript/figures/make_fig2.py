#!/usr/bin/env python3
"""Fig 2 draft (v5 layout, 6 panels a-f): "The sequence-only engine: capability and boundary".

Panel story (spec v5 §2): build the engine (2a MLM perplexity -> 2b three-stage ladder) ->
an external benchmark confirms domain adaptation (2c ProteinGym) -> what it sees (2d landscape) ->
what it covers (2e top-gain trajectories) -> is it stable / where is the boundary (2f persistence).

Data used, per panel (read-only, from report/figure_draw_v3/data/):
  2a  data/v3_panels/fig2a_mlm_perplexity.csv
  2b  data/v3_panels/fig2b_threestage.csv
  2c  data/v3_panels/fig2c_proteingym.csv
  2d  data/forecast_merged.tsv  (columns mutation / gain / pred_fitness_plus_escape)
  2e  data/v3_panels/fig2e_topgain_trajectories.csv
  2f  data/v3_panels/fig2f_persistence_decay.csv

DELIBERATE OMISSION (nothing invented in its place): spec v5 §2d describes the landscape panel as
three tiles, the third being a 7MM0 RBD structure ball (radius = site max predicted fitness,
colour = site max realized gain). This draft, as briefed, draws the two heatmaps only; the
structure tile is omitted (it is an illustration whose per-site values are the same two heatmaps)
and data/structure/7MM0.pdb is therefore not parsed here. Cells with no measured substitution stay
blank (masked, white) - never interpolated. The predicted heatmap uses pred_fitness_plus_escape and
the realized heatmap uses gain (test - train max frequency), as specified.

Figure geometry: exactly 170 mm wide x 190 mm tall (<= 195 mm); figstyle.save() keeps the size.
"""
import datetime
import textwrap

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm

import figstyle as S

H_MM = 190.0
TITLE = "Fig 2 - The sequence-only engine: capability and boundary"
PROTOCOL = ("domain adaptation (MLM) -> supervised fine-tuning (DMS) -> external benchmark -> "
            "landscape -> coverage -> persistence")
DRAFT = ("Draft layout for the illustrator. Panel letters, colours and locked numbers follow "
         "report/paper_figures_spec_v5.md (Fig 2 = 6 panels a-f).")

AA = list("ACDEFGHIKLMNPQRSTVWY")               # 20 standard amino acids, fixed row order
JN1 = [("I332V", 332), ("L452W", 452), ("V445H", 445), ("N450D", 450)]
LEGACY = [("N501Y", 501), ("E484K", 484)]


# ---------------------------------------------------------------- helpers (defined here; figstyle.py untouched)
def box(fig, x_mm, y_mm, w_mm, h_mm):
    """Axes placed by absolute mm inside a 170 mm x H_MM mm figure."""
    return fig.add_axes([x_mm / 170.0, y_mm / H_MM, w_mm / 170.0, h_mm / H_MM])


def fnote(fig, x_mm, y_mm, w_mm, text, budget_mm, size=4.9, color="#4D4D4D"):
    """One compact grey note line under a panel, wrapped to the panel width.

    The wrap width is measured on the rendered text (not estimated from a character count), and
    the result is checked against the vertical space reserved for that note. Both checks raise a
    visible WARN rather than letting a layout collision pass silently.
    """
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
    """Stricter sibling of figstyle.check_no_overlap: it also covers figure-level text, the panel
    note lines and the tick labels (figstyle walks only ax.texts / titles / legends). Only tick
    labels that fall inside their axis limits are considered, and tick-vs-tick pairs are ignored
    (adjacent ticks are spaced by the axis itself, so their boxes may touch legitimately)."""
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


def vlabel(ax, xs, ys, vals, fmt="%.3f", rot=90, size=5.0, color="#222222", dy=0.012, skip=()):
    """Value labels above positive bars / below negative bars (rotated to fit narrow panels)."""
    for k, (x, y, v) in enumerate(zip(xs, ys, vals)):
        if k in skip:
            continue
        if v >= 0:
            ax.text(x, y + dy, fmt % v, ha="center", va="bottom", fontsize=size,
                    rotation=rot, color=color, zorder=5)
        else:
            ax.text(x, y - dy, fmt % v, ha="center", va="top", fontsize=size,
                    rotation=rot, color=color, zorder=5)


# ---------------------------------------------------------------- 2a MLM perplexity
def panel_a(ax):
    hdr, rows = S.read_csv("v3_panels/fig2a_mlm_perplexity.csv")
    idx = {k: i for i, k in enumerate(hdr)}
    groups = ["time_val", "test"]
    lab = {"time_val": "time-validation", "test": "test"}
    raw = [float(next(r for r in rows if r[0] == g)[idx["raw_esm2"]]) for g in groups]
    dapt = [float(next(r for r in rows if r[0] == g)[idx["dapt"]]) for g in groups]
    pct = [next(r for r in rows if r[0] == g)[idx["note_pct_or_lineage"]] for g in groups]

    x = np.arange(len(groups))
    w = 0.30
    base = 1.0                                     # log-axis floor: bars are drawn from 1.0
    ax.set_yscale("log")
    ax.bar(x - w / 2 - 0.02, [v - base for v in raw], w, bottom=base, color=S.STAGE[0],
           edgecolor="white", linewidth=0.4, label="raw ESM2 (zero-shot)", zorder=3)
    ax.bar(x + w / 2 + 0.02, [v - base for v in dapt], w, bottom=base, color=S.STAGE[1],
           edgecolor="white", linewidth=0.4, label="DAPT (after MLM adaptation)", zorder=3)
    vlabel(ax, x - w / 2 - 0.02, raw, raw, fmt="%.2f", size=5.0)
    vlabel(ax, x + w / 2 + 0.02, dapt, dapt, fmt="%.2f", size=5.0)
    for xi, p in zip(x, pct):
        ax.text(xi, 45, p + "%", ha="center", va="center", fontsize=5.2, color="#444444")
    ax.set_xticks(x, [lab[g] for g in groups])
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(1, 130)
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    # "masked-LM perplexity" rotated needed 2.2 mm more than the left margin had
    ax.set_ylabel("perplexity")
    ax.legend(loc="upper center", bbox_to_anchor=(0.58, 1.0), frameon=False, fontsize=5.0,
              handlelength=1.1, borderaxespad=0.1, ncol=1)
    ax.text(0.03, 0.50, "improvement in 20/20\ntop lineages (both windows)",
            transform=ax.transAxes, fontsize=5.2, color=S.W["blue"], ha="left", va="top",
            fontweight="bold")
    S.panel(ax, "a", dx=0.01, dy=0.99)
    return ax


# ---------------------------------------------------------------- 2b three-stage ladder
def panel_b(ax):
    hdr, rows = S.read_csv("v3_panels/fig2b_threestage.csv")
    idx = {k: i for i, k in enumerate(hdr)}
    assays = ["ACE2_binding", "RBD_expression", "LY_CoV1404_escape"]
    lab = {"ACE2_binding": "ACE2\nbinding", "RBD_expression": "RBD\nexpression",
           "LY_CoV1404_escape": "LY-CoV1404\nescape"}
    stages = [("raw ESM PLLR (zero-shot)", "raw ESM2 PLLR", S.STAGE[0]),
              ("DAPT PLLR (zero-shot)", "DAPT PLLR", S.STAGE[1]),
              ("v3 SFT (regression)", "v3 SFT", S.STAGE[2])]
    vals = {name: [float(next(r for r in rows if r[0] == a and r[1] == name)[idx["spearman_pooled"]])
                   for a in assays] for name, _, _ in stages}

    x = np.arange(len(assays))
    w = 0.26
    for k, (name, short, col) in enumerate(stages):
        pos = x + (k - 1) * (w + 0.03)
        ax.bar(pos, vals[name], w, color=col, edgecolor="white", linewidth=0.4, label=short,
               zorder=3)
        # the negative DAPT escape bar carries its value in the annotation below instead
        vlabel(ax, pos, vals[name], vals[name], fmt="%.3f", size=5.0, dy=0.020,
               skip=(2,) if name.startswith("DAPT") else ())
    ax.axhline(0, color="#444444", linewidth=0.6)
    ax.set_xticks(x, [lab[a] for a in assays])
    ax.set_xlim(-0.58, 2.52)
    ax.set_ylim(-0.38, 0.95)
    ax.set_ylabel("pooled test Spearman")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=4.6,
              handlelength=0.9, borderaxespad=0.05, labelspacing=0.25)
    ax.annotate("slightly negative (%.3f): natural-sequence\nstatistics do not encode epitope-\n"
                "specific recognition" % vals["DAPT PLLR (zero-shot)"][2],
                xy=(2.0, -0.070), xytext=(0.97, -0.155), ha="center", va="top", fontsize=4.8,
                color=S.W["orange"],
                arrowprops=dict(arrowstyle="-", linewidth=0.6, color=S.W["orange"],
                                shrinkA=1.0, shrinkB=1.0))
    S.panel(ax, "b", dx=0.01, dy=0.99)
    return ax


# ---------------------------------------------------------------- 2c ProteinGym zero-shot
def panel_c(ax):
    hdr, rows = S.read_csv("v3_panels/fig2c_proteingym.csv")
    idx = {k: i for i, k in enumerate(hdr)}
    keys = ["binding", "expression", "mpro"]
    lab = {"binding": "ACE2\nbinding", "expression": "RBD\nexpression",
           "mpro": "Mpro\n(off-domain)"}
    rec = {r[idx["key"]]: r for r in rows}
    raw = [float(rec[k][idx["raw_spearman"]]) for k in keys]
    dapt = [float(rec[k][idx["dapt_spearman"]]) for k in keys]

    x = np.arange(len(keys))
    w = 0.32
    ax.bar(x - w / 2 - 0.02, raw, w, color=S.STAGE[0], edgecolor="white", linewidth=0.4,
           label="raw ESM2", zorder=3)
    ax.bar(x + w / 2 + 0.02, dapt, w, color=S.STAGE[1], edgecolor="white", linewidth=0.4,
           label="DAPT", zorder=3)
    vlabel(ax, x - w / 2 - 0.02, raw, raw, fmt="%.3f", size=5.0, dy=0.010)
    vlabel(ax, x + w / 2 + 0.02, dapt, dapt, fmt="%.3f", size=5.0, dy=0.010)
    ax.axhline(0, color="#444444", linewidth=0.6)
    ax.set_xticks(x, [lab[k] for k in keys])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.30, 0.62)
    # explicit ticks: the default locator also returned -0.4 and 0.8 (outside the view) and
    # matplotlib draws those labels anyway - the 0.8 one landed on the figure title
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    ax.set_ylabel("zero-shot Spearman")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=5.0,
              handlelength=1.1, borderaxespad=0.1)
    ax.text(0.50, -0.275, "RBD-specific domain adaptation,\nnot a generic LM gain",
            ha="center", va="bottom", fontsize=5.2, color=S.W["blue"], fontweight="bold")
    S.panel(ax, "c", dx=0.01, dy=0.99)
    return ax


# ---------------------------------------------------------------- 2d fitness landscape (two heatmaps)
def load_landscape():
    """Parse data/forecast_merged.tsv -> (positions, pred[pos, aa], gain[pos, aa], n_mut)."""
    path = S.os.path.join(S.DATA, "forecast_merged.tsv")
    with open(path, encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ci = {k: i for i, k in enumerate(hdr)}
        recs = []
        for line in f:
            p = line.rstrip("\n").split("\t")
            m = p[ci["mutation"]]
            wt, mut, pos = m[0], m[-1], int(m[1:-1])
            recs.append((pos, wt, mut, float(p[ci["pred_fitness_plus_escape"]]),
                         float(p[ci["gain"]])))
    positions = sorted({r[0] for r in recs})
    pi = {p: i for i, p in enumerate(positions)}
    ai = {a: i for i, a in enumerate(AA)}
    pred = np.full((len(positions), len(AA)), np.nan)
    gain = np.full((len(positions), len(AA)), np.nan)
    for pos, wt, mut, pv, gv in recs:
        assert wt != mut, "no-op substitution in forecast_merged.tsv at %d" % pos
        if mut not in ai:
            print("WARN 2d: unknown amino acid '%s' at %d - cell left blank" % (mut, pos))
            continue
        pred[pi[pos], ai[mut]] = pv
        gain[pi[pos], ai[mut]] = gv
    return positions, pred, gain, len(recs)


def panel_d(ax_pred, cax_pred, ax_gain, cax_gain):
    positions, pred, gain, n_mut = load_landscape()
    pi = {p: i for i, p in enumerate(positions)}

    for arr, ax, cax, cmap, title, cbl in [
            (pred, ax_pred, cax_pred, "RdBu_r",
             "predicted fitness (v3 composite z)", "predicted\nfitness"),
            (gain, ax_gain, cax_gain, "PuOr_r",
             "realized gain (test - train max frequency)", "realized gain")]:
        m = np.ma.masked_invalid(arr)               # blank (not interpolated) where unmeasured
        vlo, vhi = float(np.nanmin(arr)), float(np.nanmax(arr))
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("white")
        im = ax.imshow(m, aspect="auto", origin="lower", cmap=cm, interpolation="nearest",
                       norm=TwoSlopeNorm(vcenter=0.0, vmin=vlo, vmax=vhi))
        ax.set_title(title, fontsize=5.6, pad=2.5)
        cb = ax.figure.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=4.6, width=0.5, length=1.6)
        cb.outline.set_linewidth(0.4)
        cb.set_label(cbl, fontsize=4.8)
        for _, p in JN1:                            # 4 JN.1-defining sites
            if p in pi:
                ax.axvline(pi[p], color=S.W["orange"], linewidth=0.7, linestyle=(0, (2, 1.4)),
                           zorder=4)
        for _, p in LEGACY:                         # 2 legacy sites
            if p in pi:
                ax.axvline(pi[p], color="#4D4D4D", linewidth=0.7, linestyle=(0, (2, 1.4)),
                           zorder=4)
        ax.set_yticks(range(len(AA)), AA, fontsize=4.6)
        ax.tick_params(axis="y", length=0, pad=1.5)
        xu = [4, 40, 80, 120, 160]
        ax.set_xticks(xu, [str(positions[i]) for i in xu], fontsize=4.6)

    for p, _ in JN1:
        if p in pi:
            ax_pred.plot([pi[p]], [len(AA) - 0.2], marker="v", color=S.W["orange"],
                         markersize=2.4, clip_on=False, zorder=5)
    for p, _ in LEGACY:
        if p in pi:
            ax_pred.plot([pi[p]], [len(AA) - 0.2], marker="v", color="#4D4D4D",
                         markersize=2.4, clip_on=False, zorder=5)
    ax_pred.set_ylabel("amino acid", fontsize=6.0)
    ax_gain.tick_params(axis="y", left=False, labelleft=False, length=0)
    ax_pred.set_xlabel("RBD position", fontsize=5.6)
    ax_gain.set_xlabel("RBD position (%d sites carrying scored substitutions)" % len(positions),
                       fontsize=5.6)
    S.panel(ax_pred, "d", dx=0.01, dy=1.10)
    return n_mut


# ---------------------------------------------------------------- 2e top-gain trajectories
def panel_e(ax):
    hdr, rows = S.read_csv("v3_panels/fig2e_topgain_trajectories.csv")
    order = ["I332V", "L452W", "V445H", "N450D", "K356T", "Q493E", "L455S", "F486P"]
    series = {m: [] for m in order}
    for r in rows:
        if r[0] in series:
            series[r[0]].append((datetime.date.fromisoformat(r[1]), float(r[4])))
    cols = [S.STAGE[2], S.W["orange"], S.W["green"], S.W["pink"], S.W["yellow"], S.W["sky"],
            "#7B3294", "#4D4D4D"]
    for m, col in zip(order, cols):
        pts = sorted(series[m])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, linewidth=0.9, marker="o",
                markersize=1.1, markeredgewidth=0, label=m, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 0.12)
    d0 = datetime.date(2023, 11, 12)
    ax.axvline(d0, color="#444444", linewidth=0.7, linestyle="--", zorder=2)
    ax.text(d0 + datetime.timedelta(days=35), 0.105, "JN.1 dominance 2023-11-12",
            fontsize=4.8, color="#444444", ha="left", va="top")
    ax.set_ylabel("weekly frequency")   # 2.9 mm of overhang off the page before
    ax.set_xlabel("collection week")
    ax.set_xlim(datetime.date(2020, 6, 1), datetime.date(2025, 10, 1))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.88), frameon=False, fontsize=4.6,
              ncol=2, handlelength=1.0, columnspacing=0.7, labelspacing=0.25, borderaxespad=0.1)
    ax.set_title("all 8 top gainers are JN.1-defining", fontsize=5.4, loc="left", pad=2.5)
    S.panel(ax, "e", dx=0.01, dy=0.99)
    return ax


# ---------------------------------------------------------------- 2f persistence decay
def panel_f(ax):
    hdr, rows = S.read_csv("v3_panels/fig2f_persistence_decay.csv")
    idx = {k: i for i, k in enumerate(hdr)}
    order = ["7.5 weeks", "1 year", "3.5 years"]
    rec = {r[idx["baseline_staleness"]]: r for r in rows}
    bas = [float(rec[k][idx["baseline_rho"]]) for k in order]
    mod = [float(rec[k][idx["model_rho"]]) for k in order]
    ci = (float(rec["1 year"][idx["delta_ci_low"]]), float(rec["1 year"][idx["delta_ci_high"]]))
    drho = float(rec["1 year"][idx["delta_rho"]])

    x = np.arange(len(order))
    w = 0.32
    ax.bar(x - w / 2 - 0.02, bas, w, color=S.STAGE[0], edgecolor="white", linewidth=0.4,
           label="prevalence baseline (stale by the x-axis amount)", zorder=3)
    ax.bar(x + w / 2 + 0.02, mod, w, color=S.W["blue"], edgecolor="white", linewidth=0.4,
           label="frozen model (identical score in every cut)", zorder=3)
    vlabel(ax, x - w / 2 - 0.02, bas, bas, fmt="%.3f", size=5.0, rot=0, dy=0.014)
    vlabel(ax, x + w / 2 + 0.02, mod, mod, fmt="%.3f", size=5.0, rot=0, dy=0.014)
    xb0, xb1, yb = 1 - w / 2 - 0.02, 1 + w / 2 + 0.02, 0.72
    ax.plot([xb0, xb0, xb1, xb1], [yb - 0.02, yb, yb, yb - 0.02], color="#444444", linewidth=0.6)
    ax.text(1.0, yb + 0.015, "paired delta-rho = %.4f [%.4f, %.4f]" % (drho, ci[0], ci[1]),
            ha="center", va="bottom", fontsize=5.0, color="#444444")
    ax.set_xticks(x, ["7.5 weeks", "1 year", "3.5 years"])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 0.98)
    ax.set_ylabel("Spearman rho")
    ax.set_xlabel("staleness of the prevalence baseline")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=4.9,
              handlelength=1.1, borderaxespad=0.1)
    ax.text(0.985, 0.55, "the frozen model does not move with\nstaleness - no time tracking, "
                         "no leakage",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=S.W["blue"],
            fontweight="bold")
    S.panel(ax, "f", dx=0.01, dy=0.99)
    return ax


def main():
    fig = plt.figure(figsize=(S.FIG_W, H_MM / 25.4))
    fig.text(0.5, 1 - 0.5 / H_MM, TITLE, ha="center", va="top", fontsize=9, fontweight="bold")
    fig.text(0.5, 1 - 3.7 / H_MM, PROTOCOL, ha="center", va="top", fontsize=5.8, color="#666666")
    # the 'draft layout for the illustrator' line that used to be drawn here is meta-
    # information, not figure content: it collided with the tick labels of the panels it was
    # meant to annotate, and it now lives in figs_example/README.md instead

    # row 1: a b c
    # 11 mm left margin: at 8 mm the rotated y labels ran 2-3 mm off the page
    panel_a(box(fig, 11, 138, 47, 42))
    panel_b(box(fig, 59.5, 138, 46, 42))
    panel_c(box(fig, 114, 138, 46, 42))
    # row 2: d = two heatmaps (predicted | realized) with their colour bars
    n_mut = panel_d(box(fig, 20, 82, 58, 32), box(fig, 80.5, 86, 2.6, 24),
                    box(fig, 96, 82, 58, 32), box(fig, 156.5, 86, 2.6, 24))
    # row 3: e f
    panel_e(box(fig, 11, 24, 73, 40))
    panel_f(box(fig, 90, 24, 72, 40))

    fnote(fig, 8, 130.3, 47,
          "Masked-LM perplexity, log axis. 80% of time-validation rows and 74% of test rows repeat "
          "an earlier haplotype, so part of the gain is redundancy. Test residual = immune-"
          "selection-driven drift.", budget_mm=10.2, size=4.8)
    fnote(fig, 59.5, 130.3, 46,
          "Pooled test Spearman, same position-holdout split: supplementary view - the primary "
          "within-target metric is Fig 1c. SFT = v3 (0.690 / 0.738 / 0.454); the v2 recipe is not "
          "plotted.", budget_mm=10.2, size=4.8)
    fnote(fig, 114, 130.3, 46,
          "ProteinGym zero-shot on pre-SFT DAPT (no DMS label leakage). Continuous Spearman is "
          "primary; binned alternative -0.065/+0.330, -0.011/+0.284, +0.120/-0.061. n = 3,802 / "
          "3,798 / 5,725.", budget_mm=10.2, size=4.8)
    fnote(fig, 10, 73.5, 150,
          "Landscape from the %d scored substitutions (%d RBD positions); white = no measured "
          "substitution, never interpolated. The dominant JN.1/KP.3 block has 0 members in the "
          "decisive 27-mutation novel stratum and ranks 18th-113th of 121 in the full window; "
          "agreement is carried by standing variation, departures by JN.1-era sites. Ticks: orange "
          "= JN.1-defining I332V/L452W/V445H/N450D, grey = legacy N501Y/E484K." % (n_mut, 170),
          budget_mm=8.0)
    fnote(fig, 8, 15.0, 76,
          "The scored set covers what really broke out. Weekly frequency of the eight largest "
          "test-window gainers; the dashed line marks JN.1 dominance (2023-11-12). Coverage, not "
          "ranking: only V445H enters the predicted top 10% (5th of 366), 4/8 enter the top 20%; "
          "K356T sits at the 85th and Q493E at the 77th percentile. The 2020-21 decline is a "
          "denominator-dilution artefact.", budget_mm=12.8, size=4.8)
    fnote(fig, 90, 15.0, 72,
          "Outcome window 2025-09-01..2026-09-01 (95,492 sequences). Model scores are frozen, only "
          "the baseline moves: rho CI [0.214, 0.376], p@10 1.00 vs 0.60, AUC 0.973 vs 0.652. Even "
          "a one-year-stale prevalence ranking beats the model. Narrow niche: the top-10 catches 2 "
          "expanding mutations = 4.8x the 4.17% base rate (hypergeometric p = 0.061) and merging "
          "with prevalence does not help.", budget_mm=12.8, size=4.8)


    # the checks run last, after tidy_ticks() has dropped tick labels lying outside their axes (the
    # shared checker now also covers tick labels and figure-level notes, so the local duplicate that
    # used to live in this file is gone)
    S.tidy_ticks(fig)
    ok = [S.report_overlap(fig, "Fig2"), S.check_ticks(fig, "Fig2")]
    if not all(ok):
        print("NOTE: layout defects above are real - fix them, do not silence the checker")

    print("Fig2 size: %.1f x %.1f mm" % (S.FIG_W * 25.4, H_MM))
    S.save(fig, "Fig2")


if __name__ == "__main__":
    main()
