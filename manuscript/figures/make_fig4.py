#!/usr/bin/env python3
"""Fig 4 draft figure (v5 layout, 5 panels a-e).

"Honest comparison, the repaired escape boundary & the cross-virus sign boundary"

Data (all read from the delivery package's data/ folder; nothing invented):
  4a  data/v3_panels/fig4a_baseline_regression.csv
  4b  data/g21_fairness.tsv
  4c  data/v3_panels/fig4c_backbone_attribution.csv
  4d  data/v3_panels/fig4d_escape_ladder.csv
  4e  data/v4_panels/fig4d_sign_boundary.csv
Spec: report/paper_figures_spec_v5.md sec.4 (per-panel instructions, locked numbers, mandatory
      annotations) + sec.9 caveats T13 (pooled vs per-target), T14 (ladder carries label-derived
      priors), T15 (cross-virus confound clause; rabies 6/8; SARS-CoV-2 -0.0558, never -0.17).

Only writes into figs_example/. Structure copies make_fig1.py:
box(x_mm, y_mm, w_mm, h_mm) inch axes placement -> S.panel(...) -> S.text_box(...)
-> S.report_overlap(fig, name) -> S.save(fig, name).
"""
import csv
import os
import re

import numpy as np
import matplotlib.pyplot as plt

import figstyle as S

D = S.DATA


# ------------------------------------------------------------------ helpers
def rows(path):
    """Read a delivery-package CSV/TSV into a list of dicts, skipping '#' comment lines."""
    p = path if os.path.isabs(path) else os.path.join(D, path)
    with open(p, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#")]
    rdr = csv.DictReader(lines, delimiter="\t" if p.endswith((".tsv", ".txt")) else ",")
    return list(rdr)


def fnum(x):
    try:
        return float((x or "").strip())
    except ValueError:
        return None


def pick(rs, **kw):
    for r in rs:
        if all((r.get(k) or "").strip() == v for k, v in kw.items()):
            return r
    raise KeyError(kw)


def rng(s):
    """Parse a `per_target_range` cell ('Omicron_BA1 0.226 / Omicron_BA2 0.150 / Wuhan_Hu_1 0.222')
    into the numbers in file order. Returns None for empty / 'n/a' / em-dash cells."""
    s = (s or "").strip()
    if s in ("", "-", "\u2014", "n/a"):
        return None
    return [float(v) for v in re.findall(r"-?\d+\.\d+", s)]


def frame(ax, x, y_top, w, h, title, lines, colour="#555555", ts=5.0, fs=4.4, facecolor=None):
    """Fixed-size framed note. The axes MUST be in millimetre units, so the insets below are real
    millimetres; that is asserted rather than assumed, because an earlier draft of this helper was
    called with the data units of a differently scaled axes and silently drew its frame 300 mm above
    the page. Width and height are measured after drawing and reported when the content does not fit."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    fig = ax.get_figure(); fig.canvas.draw(); rend = fig.canvas.get_renderer()
    bb = ax.get_window_extent(rend)
    mmx = bb.width / fig.dpi * 25.4 / (ax.get_xlim()[1] - ax.get_xlim()[0])
    mmy = bb.height / fig.dpi * 25.4 / (ax.get_ylim()[1] - ax.get_ylim()[0])
    assert 0.98 < mmx < 1.02 and 0.98 < mmy < 1.02,         "frame(): axes must use millimetre units, got %.3f x %.3f mm per data unit" % (mmx, mmy)
    if facecolor is None:
        facecolor = colour + "10"
    ax.add_patch(FancyBboxPatch((x, y_top - h), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12", linewidth=0.8,
                                edgecolor=colour, facecolor=facecolor, zorder=2))
    ax.add_patch(Rectangle((x, y_top - h), 0.28, h, facecolor=colour, edgecolor="none", zorder=3))
    ax.text(x + 0.46, y_top - 0.9, title, fontsize=ts, fontweight="bold", color=colour,
            va="top", ha="left", zorder=4)
    body = ax.text(x + 0.46, y_top - 3.2, "\n".join(lines), fontsize=fs, color="#333333",
                   va="top", ha="left", linespacing=1.3, zorder=4)
    fig.canvas.draw()
    for lab, t in (("title", ax.texts[-2]), ("body", body)):
        wm = t.get_window_extent(renderer=rend).width / fig.dpi * 25.4
        if wm > w - 0.9:
            print("WARN frame(): %s is %.1f mm wide, box is %.1f mm at x=%.1f (%s)"
                  % (lab, wm, w, x, title[:28]))
    need = 3.2 + len(lines) * fs * 1.3 * 25.4 / 72.0 + 0.5
    if need > h:
        print("WARN frame(): content needs %.1f mm, box is %.1f mm (%s)" % (need, h, title[:32]))
    return body


ASSAYS = ["ACE2_binding", "RBD_expression", "LY_CoV1404_escape"]
TGT = ["Omicron_BA1", "Omicron_BA2", "Wuhan_Hu_1"]
TGL = ["BA.1", "BA.2", "Wuhan"]


# ------------------------------------------------------------------ 4a
def panel_a(ax):
    rs = rows("v3_panels/fig4a_baseline_regression.csv")
    # v3 per-target: the G20 three-stage rows in the SAME CSV carry all three backgrounds
    v3t = {a: [fnum(pick(rs, method="v3 SFT", task="%s (%s)" % (a, t))["pooled_spearman"]) for t in TGT]
           for a in ASSAYS}
    v3p = [0.690, 0.738, 0.454]          # v3 pooled rows: binding / expression / escape
    e2t = {a: rng(pick(rs, method="E2VD-reg (our split)", task=a)["per_target_range"]) for a in ASSAYS}
    e2p = [fnum(pick(rs, method="E2VD-reg (our split)", task=a)["pooled_spearman"]) for a in ASSAYS]
    ml_bind = fnum(pick(rs, method="MLAEP (supervised, direction-only)", task="binding")["pooled_spearman"])
    ml_row = pick(rs, method="MLAEP", task="escape (8-Ab panel vs LY-CoV1404)")
    ml_pooled = fnum(ml_row["pooled_spearman"])
    ml_pt = rng(ml_row["per_target_range"])           # file order is Wuhan / BA.1 / BA.2
    ml_pt = [ml_pt[1], ml_pt[2], ml_pt[0]]
    ev_esc = fnum(pick(rs, method="EVEscape (unsupervised)", task="escape")["pooled_spearman"])

    x = np.arange(3)
    W = 0.155
    off = (np.arange(8) - 2.5) * W                    # 3 v3 + 3 E2VD-reg + MLAEP + EVEscape
    for k, a in enumerate(ASSAYS):
        pos = x[k] + off
        ax.bar(pos[0:3], v3t[a], W * 0.9, color=S.W["blue"], edgecolor="white", linewidth=0.4,
               zorder=3)
        ax.bar(pos[3:6], e2t[a], W * 0.9, color=S.STAGE[1], edgecolor="white", linewidth=0.4,
               zorder=3)
        for xi, v in zip(pos[0:3], v3t[a]):
            if v >= 0.20:      # long bars: white label inside, as in Fig 1c
                ax.text(xi, v - 0.012, "%.3f" % v, ha="center", va="top", fontsize=4.5,
                        rotation=90, color="white", zorder=7)
            else:
                ax.text(xi, v + 0.008, "%.3f" % v, ha="center", va="bottom", fontsize=4.5,
                        rotation=90, zorder=7)
        for xi, v in zip(pos[3:6], e2t[a]):
            # negative values get their label just above the zero line: below zero it hung over the
            # category labels under the axis (caught by the tick-aware overlap check)
            ax.text(xi, v + 0.008 if v >= 0 else 0.012, "%.3f" % v, ha="center", va="bottom",
                    fontsize=4.5, rotation=90, color="#444444", zorder=7)
        if k == 0:
            ax.bar([pos[6]], [ml_bind], W * 0.9, color=S.W["orange"], edgecolor="white",
                   linewidth=0.4, zorder=3)
            ax.text(pos[6], ml_bind + 0.008, "%.3f" % ml_bind, ha="center", va="bottom",
                    fontsize=4.5, rotation=90, zorder=7)
        if k == 2:
            ax.bar([pos[6]], [ml_pooled], W * 0.9, color=S.W["orange"], edgecolor="white",
                   linewidth=0.4, zorder=3)
            # 0.704 is tall enough to reach the proxy legend, so its label goes inside the bar
            if ml_pooled >= 0.20:
                ax.text(pos[6], ml_pooled - 0.012, "%.3f" % ml_pooled, ha="center", va="top",
                        fontsize=4.5, rotation=90, color="white", zorder=7)
            else:
                ax.text(pos[6], ml_pooled + 0.008, "%.3f" % ml_pooled, ha="center",
                        va="bottom", fontsize=4.5, rotation=90, zorder=7)
            ax.plot(pos[0:3], ml_pt, linestyle="none", marker="x", markersize=3.4,
                    markeredgewidth=0.9, color=S.W["orange"], zorder=8)
            ax.bar([pos[7]], [ev_esc], W * 0.9, color=S.W["green"], edgecolor="white",
                   linewidth=0.4, zorder=3)
            ax.text(pos[7], ev_esc - 0.012, "%.3f" % ev_esc, ha="center", va="top",
                    fontsize=4.5, rotation=90, zorder=7)

    # A framed "MLAEP escape: pooled vs per-target" note used to sit here, written in 0-10 data units
    # on an axes whose y axis runs -0.08 to 0.90: the frame patch was clipped and the text landed
    # about 300 mm above the page, so the draft showed nothing there. The same statement is carried by
    # the panel-a note line under this panel and the per-target x markers drawn above, so it is not
    # redrawn (the frame() helper now asserts millimetre units instead of trusting its call site).
    ax.set_xticks(x)
    # one line only: the pooled v3 / E2VD-reg values for the same three tasks are the subject of
    # panel c, and carrying them here as a second line cost 2.5 mm of page height and repeated a fact
    ax.set_xticklabels(["ACE2 binding", "RBD expression", "LY-CoV1404 escape"])
    # 32 characters rotated are 45 mm tall and stuck out of a 30 mm axes into the (a) panel letter
    ax.set_ylabel("Spearman (holdout)", fontsize=6.5)
    ax.set_ylim(-0.08, 1.25)
    ax.axhline(0, color="#444444", linewidth=0.6)
    # Compact proxy legend (a 6-entry legend could not fit the grouped bars at this height).
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(fc=S.W["blue"], ec="white", lw=0.4),
               Patch(fc=S.STAGE[1], ec="white", lw=0.4),
               Patch(fc=S.W["orange"], ec="white", lw=0.4),
               Patch(fc=S.W["green"], ec="white", lw=0.4),
               Line2D([], [], color=S.W["orange"], marker="x", lw=0, ms=3.4, mew=0.9),
               Line2D([], [], color="black", marker="_", lw=0, ms=4.5, mew=1.0)]
    labels = ["v3, per-target", "E2VD-reg, per-target", "MLAEP (pooled)",
              "EVEscape (escape)", "MLAEP per-target escape", "E2VD-reg per-target (pooled)"]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.002, 0.998), frameon=False,
              fontsize=4.5, ncol=2, handlelength=0.9, handletextpad=0.35, borderaxespad=0.0,
              labelspacing=0.28, columnspacing=0.7)
    S.panel(ax, "a", dx=-0.048, dy=1.15)


# ------------------------------------------------------------------ 4b
def panel_b(axs):
    fair = rows("g21_fairness.tsv")
    x = np.arange(3)
    W = 0.30
    for ax, metric, ylab, ttl in ((axs[0], "spearman", "Spearman", "regression (pooled Spearman)"),
                                  (axs[1], "AUC", "AUC", "classification (AUC)")):
        rr = [pick(fair, task=t, metric=metric) for t in ASSAYS]
        ev = [float(r["e2vd"]) for r in rr]
        v3 = [float(r["v3_ours"]) for r in rr]
        ax.bar(x - W / 2, ev, W * 0.9, color=S.STAGE[0], edgecolor="white", linewidth=0.4,
               zorder=3, label="E2VD")
        ax.bar(x + W / 2, v3, W * 0.9, color=S.W["blue"], edgecolor="white", linewidth=0.4,
               zorder=3, label="v3 (ours)")
        for xi, v in zip(x - W / 2, ev):
            ax.text(xi, v + (0.016 if v >= 0 else -0.016), "%.2f" % v, ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=5.0, color="#555555")
        for xi, v in zip(x + W / 2, v3):
            ax.text(xi, v + 0.016, "%.2f" % v, ha="center", va="bottom", fontsize=5.0)
        ax.axhline(0, color="#444444", linewidth=0.6)
        ax.set_ylim(-0.12, 1.45 if metric == "AUC" else 1.30)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticks(x)
        ax.set_xticklabels(["binding", "expression", "escape"])
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontsize=5.8, pad=2.0, loc="right")
    axs[0].legend(loc="upper right", bbox_to_anchor=(0.998, 0.998), frameon=False, fontsize=5.0,
                  handlelength=1.1, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.35)
    axs[1].legend(loc="upper right", bbox_to_anchor=(0.998, 0.998), frameon=False, fontsize=5.0,
                  handlelength=1.1, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.35)
    axs[1].text(0.015, 0.99,
                "v3 all assays: AUC 0.838, accuracy 0.890, top-10% enrichment 4.17x",
                transform=axs[1].transAxes, fontsize=4.4, ha="left", va="top", color="#555555")
    S.panel(axs[0], "b", dx=-0.25, dy=1.16)


# ------------------------------------------------------------------ 4c
def panel_c(ax):
    rs = rows("v3_panels/fig4c_backbone_attribution.csv")

    def get(task, arm, col):
        try:
            return fnum(pick(rs, task=task, backbone_arm=arm)[col])
        except KeyError:
            return None

    groups = [("escape\nval AUC", "escape", "val_auc_mean"),
              ("escape\ntest corr", "escape", "test_corr_mean"),
              ("expr\ntest corr", "expr", "test_corr_mean"),
              ("bind\ntest corr", "bind", "test_corr_mean")]
    x = np.array([0.0, 1.0, 2.0, 3.0])
    xr = np.array([4.55, 5.55, 6.55])
    W = 0.30
    for k, (lab, task, col) in enumerate(groups):
        cu, es = get(task, "customize", col), get(task, "esm2", col)
        ax.bar(x[k] - W / 2, cu if cu is not None else 0.0, W * 0.9, color=S.W["orange"],
               edgecolor="white", linewidth=0.4, zorder=3,
               label="their PLM backbone" if k == 0 else None)
        ax.bar(x[k] + W / 2, es, W * 0.9, color=S.W["blue"], edgecolor="white", linewidth=0.4,
               zorder=3, label="our ESM2-650M (same config)" if k == 0 else None)
        ax.text(x[k] + W / 2, es + 0.016, "%.4f" % es, ha="center", va="bottom", fontsize=4.7,
                rotation=90, zorder=7)
        if cu is None:
            ax.text(x[k] - W / 2, 0.02, "n/a\n(demo rows\ncarry no\nsequences)", ha="center", va="bottom",
                    fontsize=4.5, color="#888888", linespacing=1.35)
        else:
            ax.text(x[k] - W / 2, cu + 0.016, "%.4f" % cu, ha="center", va="bottom",
                    fontsize=4.7, rotation=90, color="#444444", zorder=7)
    e2 = [0.199, 0.281, -0.029]
    v3 = [0.690, 0.738, 0.454]
    ax.bar(xr - W / 2, e2, W * 0.9, color=S.STAGE[1], edgecolor="white", linewidth=0.4, zorder=3,
           label="their architecture, our split")
    ax.bar(xr + W / 2, v3, W * 0.9, color="#00456E", edgecolor="white", linewidth=0.4, zorder=3,
           label="v3 (ours), our split")
    for xi, v in zip(xr - W / 2, e2):
        ax.text(xi, v + 0.016 if v >= 0 else 0.020, "%.3f" % v, ha="center", va="bottom",
                fontsize=4.7, rotation=90, color="#444444", zorder=7)
    for xi, v in zip(xr + W / 2, v3):
        ax.text(xi, v + 0.016, "%.3f" % v, ha="center", va="bottom", fontsize=4.7,
                rotation=90, zorder=7)
    ax.axhline(0, color="#444444", linewidth=0.6)
    ax.axvline(3.78, color="#BBBBBB", linewidth=0.7, linestyle=":")
    ax.set_xticks(np.concatenate([x, xr]))
    ax.set_xticklabels([g[0] for g in groups] + ["binding", "expression", "escape"])
    ax.text(1.9, -0.050, "their home data & folds (same CV protocol)",
            ha="center", va="top", fontsize=5.0, color="#555555")
    ax.text(5.55, -0.050, "our position-holdout split", ha="center", va="top",
            fontsize=5.0, color="#555555")
    ax.set_ylabel("correlation / AUC")
    ax.set_xlim(-0.75, 7.35)
    ax.set_ylim(-0.09, 1.30)
    ax.legend(loc="lower left", bbox_to_anchor=(0.004, 0.02), frameon=False, fontsize=4.6,
              ncol=1, handlelength=0.9, handletextpad=0.35, borderaxespad=0.0, labelspacing=0.4)
    # two in-axes blocks used to sit here: the E2VD/v3 numbers they printed are exactly the bar
    # values drawn above, and the AUC numbers moved into the panel-b note (a fact twice is a defect)
    ax.set_ylim(-0.09, 1.45)
    S.panel(ax, "c", dx=-0.046, dy=1.12)


# ------------------------------------------------------------------ 4d
def panel_d(axL, ax_in):
    """Fig 4d - escape-repair ladder: 3 solid rungs + 1 arrow note + structure inset.

    2026-09-19 (user instruction): the grey "tried and rejected" band was REMOVED. Its three
    controlled negatives do not disappear - they move into this panel's note line (NOTE["d"]), so
    the negative fact keeps a home inside the figure without holding panel area (R0: a panel that
    can only be written as "we tried it, it failed" does not occupy a main-figure panel). The width
    the band used to take now goes to the ladder and to the structure inset.
    """
    rs = rows("v3_panels/fig4d_escape_ladder.csv")
    by = {r["stage"]: r for r in rs}
    solid = ["v3_reg_head", "stage_A_prime", "stage_C"]
    snames = ["evaluated output (v3 reg head)", "rank-on-reg head (A-prime)",
              "epitope-distance feature (Stage C)"]
    x = np.arange(3)
    W = 0.52
    for k, s in enumerate(solid):
        vals = [float(by[s][t]) for t in TGL]
        axL.bar(x + (k - 1) * W, vals, W * 0.86, color=S.STAGE[k], edgecolor="white",
                linewidth=0.4, zorder=3)
        for xi, v in zip(x + (k - 1) * W, vals):
            if v >= 0.20:
                axL.text(xi, v - 0.012, "%.3f" % v, ha="center", va="top", fontsize=4.6,
                         rotation=90, color="white" if k == 2 else "black", zorder=7)
            else:
                axL.text(xi, v + 0.010, "%.3f" % v, ha="center", va="bottom", fontsize=4.6,
                         rotation=90, zorder=7)
    for k, lab in enumerate(["+0.098", "+0.066", "+0.117"]):
        lo, hi = x[k] - W, x[k] + W
        # brackets sit just above the tallest bar: at 0.398-0.406 their labels ran into the
        # horizontal legend that now lives at the top of this (much wider) ladder axes
        axL.plot([lo, hi], [0.348, 0.348], color="#333333", linewidth=0.6, zorder=5)
        axL.plot([lo, lo], [0.343, 0.353], color="#333333", linewidth=0.6, zorder=5)
        axL.plot([hi, hi], [0.343, 0.353], color="#333333", linewidth=0.6, zorder=5)
        axL.text(x[k], 0.358, lab, ha="center", va="bottom", fontsize=5.0, color="#333333")
    axL.axhline(0.3, color=S.W["orange"], linewidth=0.8, linestyle=":")
    axL.text(2.42, 0.296, "0.3 criterion", ha="right", va="top", fontsize=4.7, color=S.W["orange"])
    axL.set_xticks(x); axL.set_xticklabels(TGL)
    axL.set_xlim(-0.62, 2.62); axL.set_ylim(-0.05, 0.52)
    axL.set_ylabel("within-target Spearman", fontsize=5.5)
    axL.axhline(0, color="#444444", linewidth=0.6)
    # the mandated arrow note (zero-retraining head swap) is DRAWN, not implied: the CSV marks the
    # v3_rank_head row "arrow_note" and the first draft silently omitted it. Two title lines keep it
    # clear of the bar labels and the improvement brackets.
    sw = [float(by["v3_rank_head"][t]) for t in TGL]
    axL.set_title(u"escape-repair ladder (dagger)  \u2192 head swap alone: %.3f / %.3f / %.3f, "
                  u"zero retraining" % tuple(sw), fontsize=5.6, pad=2.4)
    # the ladder is now 118 mm wide, so the old lower-left 3-row legend ran into the bar labels;
    # it sits horizontally above the improvement brackets instead (short names, spelled out in NOTE d)
    axL.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=S.STAGE[k], ec="white", lw=0.4)
                        for k in range(3)],
               labels=["v3 reg head", "A-prime (rank_on_reg)", "Stage C (+epitope)"],
               loc="upper center", bbox_to_anchor=(0.5, 1.002), frameon=False, ncol=3,
               fontsize=4.7, handlelength=0.9, handletextpad=0.4, borderaxespad=0.0,
               columnspacing=1.1)

    # structure inset: an EMPTY, LABELLED frame on purpose. The 7MMO surface (bebtelovimab /
    # LY-CoV1404 Fab + Spike S1, 2.43 A) coloured by the min C-alpha distance to the Fv
    # (data/structure/bebtelovimab_epitope_distances.tsv) is an illustrator task; no structural
    # number is fabricated in this draft (spec sec.4d: the inset is an illustration of the
    # injected prior, not a piece of evidence).
    # TRAP T20: the drawn entry MUST be 7MMO - that is the complex the distances were measured
    # in. 7MM0 is Spike + B1-182.1 (a different antibody): drawing it would show the wrong Fv
    # and paste 7MMO-derived distances onto another surface. 7MM0 is only panel 2d's scaffold.
    ax_in.set_xlim(0, 1); ax_in.set_ylim(0, 1)
    ax_in.set_xticks([]); ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_linestyle((0, (3, 2))); sp.set_color("#888888")
    ax_in.add_patch(plt.Rectangle((0.02, 0.04), 0.96, 0.92, transform=ax_in.transAxes,
                                  facecolor="#F4F4F4", edgecolor="none", zorder=0))
    ax_in.text(0.5, 0.5,
               "structure inset - PLACEHOLDER\n"
               "7MMO (bebtelovimab Fab +\n"
               "Spike S1, 2.43 A) coloured\n"
               "by min C-alpha distance to\n"
               "the Fv - rendered by the\n"
               "illustrator",
               transform=ax_in.transAxes, ha="center", va="center", fontsize=4.0,
               color="#555555", linespacing=1.5, zorder=3)
    S.panel(axL, "d", dx=0.01, dy=1.10)


# ---------------------------------------------------------------- 4e monoclonal sign boundary
def panel_e(axL, axR):
    """Fig 4e - monoclonal-only sign boundary (rebuilt 2026-09-19 on the user's instruction).

    The serum arm was removed from this panel and moved to Supplementary Fig. S18. This panel keeps
    EVERY monoclonal dataset, including the two that do not support the headline (Lassa negative,
    rabies not significant) and the within-SARS-CoV-2 summary row: keeping only the positive
    antigens would hide the null on our own virus, which is the one null a reader will look for.
    Protocol: all rows are raw-ESM2 site PLLR (no adaptation, no fine-tuning). The within-virus row
    is the RAW pooled value (+0.011, n = 778, p = 0.75); the DAPT counterpart (-0.056, p = 0.12) is
    stated in the panel note. The earlier draft mixed the two protocols in one panel (raw rows
    against a DAPT summary value) - trap T15 now forbids that.
    """
    long_rows = rows("v3_panels/fig4e_monoclonal_sign.csv")
    st = {r["antigen"]: r for r in rows("v3_panels/fig4e_row_stats.csv")}
    order = [("H3N2_HK19", "H3N2 HA HK19 (31)"), ("H5N1_HA", "H5N1 HA (9)"),
             ("RSV_F", "RSV F (7)"), ("rabies_G", "Rabies G (8)"), ("Lassa_GPC", "Lassa GPC (6)")]
    ys = {a: 5.5 - k for k, (a, _) in enumerate(order)}
    ys["SARS_CoV_2"] = 0.3
    # the within-virus row is a different kind of object: a pooled correlation, not a selection set
    axL.axhspan(-0.35, 0.95, color="#F1F1F1", zorder=0)
    axL.axvline(0, color="#444444", linewidth=0.7, linestyle="--", zorder=2)
    for a, lab in order:
        vals = [float(r["spearman"]) for r in long_rows if r["antigen"] == a]
        m = float(st[a]["mean_spearman"])
        assert len(vals) == int(st[a]["n"]), (a, len(vals))
        axL.plot(vals, np.full(len(vals), ys[a]), linestyle="none", marker="o", markersize=2.2,
                 markerfacecolor=S.W["blue"] if m > 0 else S.W["orange"], markeredgecolor="none",
                 alpha=0.85, zorder=4)
        axL.plot([m], [ys[a]], marker="|", markersize=6.5, markeredgewidth=1.1,
                 color="#222222", zorder=5)
    sv = [r for r in long_rows if r["antigen"] == "SARS_CoV_2"]
    assert len(sv) == 1, len(sv)
    v = float(sv[0]["spearman"])
    axL.plot([v], [ys["SARS_CoV_2"]], linestyle="none", marker="D", markersize=3.6,
             markerfacecolor=S.W["green"], markeredgecolor="none", zorder=5)
    axL.text(v + 0.006, ys["SARS_CoV_2"], "pooled, n = 778", fontsize=4.4, va="center",
             ha="left", color="#333333", zorder=6)
    axL.set_yticks([ys[a] for a, _ in order] + [ys["SARS_CoV_2"]])
    axL.set_yticklabels([lab for _, lab in order] + ["SARS-CoV-2 RBD"], fontsize=4.6)
    axL.tick_params(axis="y", length=0)
    axL.set_ylim(-0.75, 6.3)
    axL.set_xlim(-0.062, 0.225)
    axL.set_xticks([-0.05, 0.0, 0.05, 0.10, 0.15, 0.20])
    axL.set_xticklabels(["-0.05", "0", "0.05", "0.10", "0.15", "0.20"], fontsize=4.6)
    axL.set_xlabel("raw-ESM2 site PLLR vs monoclonal escape (Spearman)", fontsize=5.4)

    # right half: two framed blocks in millimetre units (this axes is 62 x 17 mm)
    axR.set_axis_off(); axR.set_xlim(0, 62); axR.set_ylim(0, 16)
    frame(axR, 1.0, 15.5, 29.0, 15.0, "claim",
          [u"naturalness tracks monoclonal",
           u"escape outside SARS-CoV-2",
           u"(31/31, 7/9, 6/7, 6/8 positive);",
           u"within SARS-CoV-2 RBD it is",
           u"null - a screening prior, not",
           u"an escape predictor"],
          S.W["blue"], facecolor="#F2F7FB", ts=4.8, fs=4.1)
    frame(axR, 31.5, 15.5, 29.5, 15.0, "counts and exact intervals",
          [u"positive / n, mean:",
           u"31/31 +0.118; 7/9 +0.021;",
           u"6/7 +0.051; 6/8 +0.054;",
           u"2/6 -0.014",
           u"Jeffreys 95% lower bounds:",
           u"0.92/0.46/0.50/0.41/0.08"],
          S.W["green"], facecolor="#F1F8F5", ts=4.8, fs=4.1)
    S.panel(axL, "e", dx=-0.002, dy=1.10)


# ------------------------------------------------------------------ layout
def main():
    """Fig 4 layout: 170 mm x 195 mm, five panels a-e.
    a full-width grouped bars | b regression & AUC | c two-block attribution |
    d ladder (three solid rungs + head-swap arrow note) with a placeholder structure inset
    | e monoclonal-only sign boundary (the serum arm lives in Supplementary Fig. S18).

    The rows are packed by figstyle.pack_rows() from the measured tight bounding boxes, so a panel
    note can never land on the descending tick labels of the panel above it (which is what the first
    hand-placed version did). The y values in box() below are provisional and get replaced."""
    W_IN, H_IN = 6.6929, 195 / 25.4
    fig = plt.figure(figsize=(W_IN, H_IN))

    def box(x, y, w, h):
        return fig.add_axes([x / 170.0, y / 195.0, w / 170.0, h / 195.0])

    axa = box(10, 151, 154, 30)
    panel_a(axa)
    axb = [box(30.0, 110, 58, 26), box(99.0, 110, 65, 26)]
    panel_b(axb)
    axc = box(10, 69, 154, 26)
    panel_c(axc)
    # row d: with the "tried and rejected" band gone (2026-09-19) the ladder takes the width the
    # band used to hold; the structure inset keeps its own 30 mm column at the right margin (it used
    # to sit ON TOP of the right ladder half and bury its bar labels).
    axdL = box(14, 25, 118, 21)
    axin = fig.add_axes([139.0 / 170.0, 26.0 / 195.0, 30.0 / 170.0, 19.0 / 195.0])
    panel_d(axdL, axin)
    # row e: monoclonal-only strip (72 mm) + two framed blocks (62 x 17 mm) side by side; the serum
    # arm that used to be drawn here moved to Supplementary Fig. S18.
    axeL = box(30, 3, 72, 16)
    axeR = box(104, 3, 62, 16)
    panel_e(axeL, axeR)

    # one compact note per panel (spec sec.4 mandatory annotations); notes are wrapped by
    # figstyle.note() to the 160 mm text column - fig.text does no wrapping of its own
    NOTE = {
        "a": "a  pooled escape inflates MLAEP; per-target is the honest column. MLAEP binding is only "
             "available pooled (0.054) and its per-target axis reverses on Wuhan (-0.52**, binary "
             "probability).",
        "b": "b  * the escape AUC rides on label-derived site priors - the honest escape comparison is "
             "the regression column. E2VD-reg uses its frozen single-sequence pipeline: no paired "
             "WT/mutant delta, no PLLR, no physicochemical features. Escape 10-fold val AUC 0.8606 "
             "+/- 0.006 vs 0.8580 +/- 0.008; official reference 0.8711 / 0.6970 reproduced (corr "
             "0.6753 / 0.6713).",
        "c": "c  the gap is architecture & feature design (paired WT/mutant delta + PLLR + "
             "physicochemical features) and the protocol (position-holdout), not the PLM backbone. "
             "bind/customize is n/a: that artifact's demo rows carry no sequences (e2vd_home/bind/ has "
             "only the esm2 arm). v3 numbers here are the deployed model with site priors; the no-prior "
             "primary metric is Fig 1c (binding 0.735/0.677/0.585).",
        "d": "d  dagger: the whole ladder uses the rank-selected protocol with label-derived site priors; "
             "the primary no-prior protocol is Fig 1c. Priors alone reach 0.314 on BA.1 (C110 0.310 = "
             "first panel antibody above 0.3; C002 +0.067). The structure inset illustrates the injected "
             "prior, not evidence. Tried and rejected, not drawn as bars (controlled negatives): reweight "
             "without the shared head 0.210/-0.051/-0.042; antibody encoder 0.302/0.126/0.002; attention "
             "bias 0.308/0.117/0.065.",
        "e": "e  every row is raw-ESM2 site PLLR (no adaptation, no fine-tuning); the within-SARS-CoV-2 "
             "row is the raw pooled value, whose DAPT counterpart reads -0.056 (n = 778, p = 0.12) - the "
             "earlier draft mixed the two protocols in this panel. Virus-level multiplicity correction "
             "leaves no single dataset significant (rabies p = 0.43, Lassa 0.69, H3N2 0.48), and selections "
             "inside one dataset are correlated: 31/31 is not 31 independent tests. The polyclonal serum "
             "arm (H3N2 Perth09 0/20, H5N1 11/13, RSV F 5/5) moved to Supplementary Fig. S18.",
    }
    bands = [("row", [axa]), ("note", NOTE["a"], dict(x_mm=10.0, w_mm=158.0)),
             ("row", axb), ("note", NOTE["b"], dict(x_mm=10.0, w_mm=158.0)),
             ("row", [axc]), ("note", NOTE["c"], dict(x_mm=10.0, w_mm=158.0)),
             ("row", [axdL, axin]), ("note", NOTE["d"], dict(x_mm=10.0, w_mm=158.0)),
             ("row", [axeL, axeR]), ("note", NOTE["e"], dict(x_mm=8.0, w_mm=158.0))]
    S.pack_rows(fig, bands, top_mm=192.0, gap_mm=2.0, bottom_mm=0.6, name="Fig4")

    # checks run last, after tidy_ticks has dropped tick labels that lie outside their axes
    S.tidy_ticks(fig)
    ok = [S.report_overlap(fig, "Fig4"), S.check_ticks(fig, "Fig4")]
    if not all(ok):
        print("NOTE: layout defects above are real - fix them, do not silence the checker")

    S.save(fig, "Fig4")


if __name__ == "__main__":
    main()
