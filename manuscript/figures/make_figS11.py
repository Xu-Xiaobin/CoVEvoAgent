#!/usr/bin/env python3
"""Fig S11 draft figure (v5 layout, 2 panels a-b): the demoted four-origin emergence replay.

Fig S11 is where the negative panels of the old Fig 2a/2b went when the R0 criterion moved them out
of the main figures (AGENTS.md, PROTOCOL.md sec.5): the model's emergence forecasts are weak at every
origin and a plain past-8-week growth-rate baseline beats them everywhere, so the fact cannot be
written as a positive main-line statement - but it must still have a home, with a pointer from the
text. Numbers come from data/v3_panels/figS11_emergence_zero_signal.csv (built by build_panels.py
from the package's r9a replay table and the G11 fitness_forecast report); nothing is invented here.

Layout 170 mm x 96 mm: a four-origin bars | b quartile expansion (Q1 vs Q4).
Run: python make_figS11.py   ->  FigS11.png / FigS11.pdf
"""
import os
import numpy as np
import matplotlib.pyplot as plt

import figstyle as S

H_MM = 74.0
TITLE = "Fig S11 - Emergence forecasting: a null result, per origin"
PROTOCOL = ("four r9a replay origins (2021-06-30 / 2021-12-31 / 2022-06-30 / 2022-12-31); "
            "model = v3 fitness(+escape) vs a past-8-week growth-rate baseline")


def rows(name):
    hdr, out = S.read_csv("v3_panels/" + name)
    idx = {k: i for i, k in enumerate(hdr)}
    return [r for r in out], idx


# ---------------------------------------------------------------- S11a per-origin replay
def panel_a(ax):
    rs, idx = rows("figS11_emergence_zero_signals.csv" if False else "figS11_emergence_zero_signal.csv")
    orig = [r for r in rs if r[idx["kind"]] == "origin"]
    assert len(orig) == 4, orig
    labs = [r[idx["label"]] for r in orig]
    model = [float(r[idx["model_or_rate"]]) for r in orig]
    lo = [float(r[idx["ci_low_or_p"]]) for r in orig]
    hi = [float(r[idx["ci_high"]]) for r in orig]
    grow = [float(r[idx["growth8wk"]]) for r in orig]
    pllr = [float(r[idx["dapt_pllr"]]) for r in orig]
    part = [float(r[idx["partial_or_n_expanded"]]) for r in orig]
    n = [int(r[idx["n"]]) for r in orig]
    # the four series are the same four values locked in PROTOCOL.md sec.6 / spec v5 sec.6
    assert [round(v, 4) for v in model] == [0.0568, 0.0049, 0.0252, 0.1516], model
    assert [round(v, 4) for v in grow] == [0.5509, 0.4895, 0.5329, 0.4062], grow
    assert [round(v, 4) for v in part] == [0.0341, -0.0239, -0.0015, 0.0954], part

    x = np.arange(4)
    w = 0.19
    series = [(model, "model, v3 fitness(+escape)", S.W["blue"], -1.5),
              (grow, "8-week growth baseline", S.STAGE[0], -0.5),
              (pllr, "DAPT PLLR", S.W["orange"], 0.5),
              (part, "model | growth (partial)", S.W["green"], 1.5)]
    for vals, lab, col, k in series:
        xx = x + k * w
        ax.bar(xx, vals, w * 0.88, color=col, edgecolor="white", linewidth=0.4, zorder=3,
               label=lab)
        for xi, v in zip(xx, vals):
            above = v >= 0
            ax.text(xi, v + (0.012 if above else -0.012), "%.3f" % v, ha="center",
                    va="bottom" if above else "top", fontsize=4.4, rotation=90, zorder=7,
                    color="#333333")
    ax.errorbar(x - 1.5 * w, model, yerr=[np.array(model) - np.array(lo), np.array(hi) - np.array(model)],
                fmt="none", ecolor="#222222", elinewidth=0.6, capsize=1.6, zorder=6)
    ax.axhline(0, color="#444444", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n(n = %d)" % (l, k) for l, k in zip(labs, n)], fontsize=5.2)
    ax.set_ylabel("Spearman vs realized gain", fontsize=6.2)
    ax.set_ylim(-0.30, 0.95)
    ax.legend(loc="upper left", bbox_to_anchor=(0.002, 0.955), frameon=False, fontsize=4.8,
              ncol=2, handlelength=1.0, handletextpad=0.35, borderaxespad=0.0, labelspacing=0.25,
              columnspacing=0.8)
    ax.set_title("the growth baseline wins at every origin; the model's own signal is ~0",
                 fontsize=5.4, pad=2.4)
    S.panel(ax, "a", dx=0.005, dy=1.06)


# ---------------------------------------------------------------- S11b quartile expansion
def panel_b(ax):
    rs, idx = rows("figS11_emergence_zero_signal.csv")
    q = [r for r in rs if r[idx["kind"]] == "quartile"]
    ch = [r for r in rs if r[idx["kind"]] == "chi2_q1_vs_q4"][0]
    assert len(q) == 2 and q[0][idx["label"]] == "Q1_low", q
    rate = [100 * float(r[idx["model_or_rate"]]) for r in q]
    ns = [int(r[idx["n"]]) for r in q]
    ne = [int(r[idx["partial_or_n_expanded"]]) for r in q]
    chi2 = float(ch[idx["model_or_rate"]]); p = float(ch[idx["ci_low_or_p"]])
    assert abs(rate[0] - 5.07) < 0.02 and abs(rate[1] - 9.42) < 0.02, rate
    assert (chi2, round(p, 3)) == (1.3477, 0.246), (chi2, p)

    x = np.arange(2)
    ax.bar(x, rate, 0.44, color=[S.STAGE[0], S.W["blue"]], edgecolor="white", linewidth=0.4,
           zorder=3)
    for xi, v, k, e in zip(x, rate, ns, ne):
        ax.text(xi, v + 0.25, "%.1f%%" % v, ha="center", va="bottom", fontsize=5.4, zorder=7)
        ax.text(xi, 0.35, "%d / %d" % (e, k), ha="center", va="bottom", fontsize=4.6,
                color="white", zorder=7)
    ax.plot([0, 1], [12.4, 12.4], color="#333333", linewidth=0.7, zorder=5)
    ax.plot([0, 0], [12.0, 12.8], color="#333333", linewidth=0.7, zorder=5)
    ax.plot([1, 1], [12.0, 12.8], color="#333333", linewidth=0.7, zorder=5)
    ax.text(0.5, 12.9, "chi2 = %.2f, p = %.3f  ->  n.s." % (chi2, p), ha="center", va="bottom",
            fontsize=5.0, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1 (lowest\npredicted fitness)", "Q4 (highest\npredicted fitness)"],
                       fontsize=5.2)
    ax.set_ylabel("share reaching >= 1% (%)", fontsize=6.2)
    ax.set_ylim(0, 15.6)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    # short title on purpose: the 67-character version was 64 mm wide in a 50 mm panel and printed
    # itself across the (b) panel letter
    ax.set_title("right direction, not significant", fontsize=5.4, pad=2.4)
    S.panel(ax, "b", dx=-0.075, dy=1.06)


# ---------------------------------------------------------------- layout
def main():
    """Fig S11 layout: 170 mm x 96 mm, two panels a-b side by side with one note line each."""
    fig = plt.figure(figsize=(S.FIG_W, H_MM / 25.4))

    def box(x, y, w, h):
        return fig.add_axes([x / 170.0, y / H_MM, w / 170.0, h / H_MM])

    axa = box(12, 40, 93, 44)
    panel_a(axa)
    axb = box(112, 40, 50, 44)
    panel_b(axb)

    NOTE = {
        "a": "a  the model's rank correlation is +0.057 / +0.005 / +0.025 / +0.152 (only the last origin "
             "excludes 0) while the plain past-8-week growth-rate baseline reaches +0.551 / +0.489 / "
             "+0.533 / +0.406, and DAPT PLLR anti-predicts (-0.221 / -0.121 / -0.122 / -0.174). After "
             "partialling the growth baseline out, what is left of the model is +0.034 / -0.024 / -0.002 "
             "/ +0.095. This panel is the reason the emergence claim was demoted to a triage statement: "
             "it is a null result for forecasting, kept here with a pointer from the text.",
        "b": "b  quartiles are cut on the predicted score of the same 552-mutation training-era cohort "
             "(138 per group); Q2 and Q3 were never computed in the artifact, and each origin needs its "
             "own cut points, so only the 2022-12 origin is drawn. Direction is right (5.1% -> 9.4%), "
             "the difference is not significant, and no origin is corrected for multiple comparisons.",
    }
    bands = [("row", [axa, axb]), ("note", NOTE["a"], dict(x_mm=9.0, w_mm=152.0)),
             ("note", NOTE["b"], dict(x_mm=9.0, w_mm=152.0))]  # wrapped to 152 mm by figstyle.note
    S.pack_rows(fig, bands, top_mm=72.0, gap_mm=2.2, bottom_mm=1.0, name="FigS11")

    # checks run last, after tidy_ticks has dropped tick labels that lie outside their axes
    S.tidy_ticks(fig)
    ok = [S.report_overlap(fig, "FigS11"), S.check_ticks(fig, "FigS11")]
    if not all(ok):
        print("NOTE: layout defects above are real - fix them, do not silence the checker")

    print("FigS11 size: %.1f x %.1f mm" % (S.FIG_W * 25.4, H_MM))
    S.save(fig, "FigS11")


if __name__ == "__main__":
    main()
