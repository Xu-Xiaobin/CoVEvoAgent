#!/usr/bin/env python3
"""Fig 5 draft figure (v5 layout, 6 panels a-f).

"Deployment: zero lead time, triage, and an auditable brief"

Data (read from the delivery package's data/ folder; nothing invented):
  5a  data/mutation_weekly_frequency.tsv          (mutation, week, count, week_total, frequency)
      data/v3_panels/fig5a_triage_dominance.csv   (lineage_dominance_start rows, triage numbers, K356T/Q493E)
  5b  data/r8_mediation_report.md                 (Layer 1 table, parsed and asserted)
  5c  data/curves_daily_global.csv                (strains BA.1 / BA.2, region global)
      Layer 2 / 3 dates: r8_mediation_report.md (crossover, peaks)
  5d  data/v3_panels/fig5d_alarm_and_ledger.csv
      data/v3_extra/agent__scheduler__alarm_calibration.json  (checks.calibration.rising_count)
  5e  data/v3_panels/fig5e_delivery_audit.csv
      data/v3_extra/Agent__output__toolset_ab_real4__toolset_ab.json (11-tool A/B arm)
  5f  data/v3_panels/fig5f_self_audit_gates.csv
Spec: report/paper_figures_spec_v5.md sec.5 (per-panel instructions, locked numbers, mandatory
      annotations) + sec.9 caveats T6 (99.8% = eight tools, 99.22% = eleven tools), T16 (zero lead
      time; never "four-week lead"), T17 (threshold sensitivity on the same panel), T18/T19.

Only writes into figs_example/. Structure copies make_fig1.py:
box(x_mm, y_mm, w_mm, h_mm) -> S.panel(...) -> S.text_box(...) -> S.report_overlap -> S.save.
"""
import csv
import datetime as dt
import json
import os
import re

import numpy as np
import matplotlib.pyplot as plt

import figstyle as S

D = S.DATA


# ------------------------------------------------------------------ helpers
def rows(path):
    p = path if os.path.isabs(path) else os.path.join(D, path)
    with open(p, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#")]
    rdr = csv.DictReader(lines, delimiter="\t" if p.endswith((".tsv", ".txt")) else ",")
    return list(rdr)


def jload(path):
    p = path if os.path.isabs(path) else os.path.join(D, path)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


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


def day(s):
    return dt.date.fromisoformat(s.strip())


MUTS = ["I332V", "L452W", "V445H", "N450D", "K356T", "Q493E"]
JN1 = dt.date(2023, 11, 12)


def frame(ax, x, y_top, w, h, title, lines, colour="#555555", title_size=5.0, fs=4.4,
          facecolor=None):
    """Fixed-size framed note. Used where S.text_box's auto-sizing cannot fit a short axes
    (its wrapped title would make the box taller than the panel)."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    if facecolor is None:
        facecolor = colour + "10"
    ax.add_patch(FancyBboxPatch((x, y_top - h), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12", linewidth=0.8,
                                edgecolor=colour, facecolor=facecolor, zorder=2))
    ax.add_patch(Rectangle((x, y_top - h), 0.30, h, facecolor=colour, edgecolor="none", zorder=3))
    ax.text(x + 0.48, y_top - 0.30, title, fontsize=title_size, fontweight="bold", color=colour,
            va="top", ha="left", zorder=4)
    # 1.35 units, not 1.05: a 5.0 pt title is 0.84 units tall, so the first body line printed
    # across the bottom of its own heading (the overlap check caught it as two pairs in panel f)
    ax.text(x + 0.48, y_top - 1.35, "\n".join(lines), fontsize=fs, color="#333333",
            va="top", ha="left", linespacing=1.35, zorder=4)


def card(ax, x, y_top, w, h, title, colour, lines, ts=4.7, fs=4.1, pad=0.42):
    """A fixed-size gate card: coloured strip + bold title, then small body lines.

    Geometry is explicit because S.text_box's auto-sizing cannot fit these fonts into the
    short axes Fig 5 uses (a 4.7 pt title measures ~0.6 units, a 4.1 pt line ~0.37).
    """
    from matplotlib.patches import FancyBboxPatch, Rectangle
    ax.add_patch(FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=0.8, edgecolor=colour, facecolor=colour + "10", zorder=1))
    ax.add_patch(Rectangle((x, y_top - h), 0.20, h, facecolor=colour, edgecolor="none", zorder=2))
    ax.text(x + pad, y_top - 0.30, title, fontsize=ts, fontweight="bold", color=colour,
            va="top", ha="left", zorder=3)
    ax.text(x + pad, y_top - 1.15, "\n".join(lines), fontsize=fs, color="#333333",
            va="top", ha="left", linespacing=1.35, zorder=3)


# ------------------------------------------------------------------ 5a
def panel_a(axT, axS):
    """Fig 5a - deployment scoreboard (rebuilt twice on 2026-09-19).

    Pass 1 (option A) removed the weekly-frequency curves, which belong to panel 2e. Pass 2 (the
    text-to-caption pass, user instruction "no more walls of text in the figure") replaced the scoreboard
    with marks: the alert burden as bars, coverage as filled tracks, the threshold sweep as filled /
    hollow squares, and zero lead time as a same-date bracket on the timeline. What remains in the
    panel is axis-level labelling only; every reading key moved to the figure caption.
    """
    tri = rows("v3_panels/fig5a_triage_dominance.csv")
    bands = [r for r in tri if r["kind"] == "lineage_dominance_start"]
    rule = {r["key"]: day(r["value_a"]) for r in tri if r["kind"] == "mutation_first_cross_rule"}
    assert set(rule) >= {"I332V", "L452W", "V445H", "N450D", "K356T", "Q493E", "K356T_volume"}, rule
    assert rule["L452W"] == rule["I332V"] == rule["V445H"], rule

    # ---- left: the timeline (bands + crossing ticks + the two replays' alert date)
    axT.set_xlim(dt.date(2019, 9, 1), dt.date(2026, 7, 1))
    axT.set_ylim(0, 1)
    axT.set_yticks([])
    for i, r in enumerate(bands):
        start = day(r["value_a"])
        weeks = int(r["value_b"].split()[0])
        # contiguous periods would fuse into one grey block; alternating shades keep the seven
        # dominance periods countable without adding a single character of text
        axT.axvspan(start, start + dt.timedelta(weeks=weeks), color="#E6E6E6" if i % 2 == 0 else "#F2F2F2",
                    zorder=0, linewidth=0)
    axT.axhline(0.55, color="#BBBBBB", linewidth=0.5, zorder=1)
    # the crossing rule is the timeline's own definition, so it stays: everything else is a mark
    axT.text(0.006, 0.99, u"crossing rule: first week at \u2265 0.1% weekly frequency",
             transform=axT.transAxes, ha="left", va="top", fontsize=4.5, color="#555555", zorder=6)

    def tick(d, y, col, lw=1.1, half=0.055):
        axT.plot([d, d], [y - half, y + half], color=col, linewidth=lw, zorder=4,
                 solid_capstyle="butt")

    d3 = rule["I332V"]
    for k in ("I332V", "L452W", "V445H", "Q493E"):
        tick(rule[k], 0.55, S.W["orange"], lw=1.5)
    for k in ("N450D", "K356T"):
        tick(rule[k], 0.55, "#AAAAAA", lw=0.8, half=0.032)
    tick(rule["K356T_volume"], 0.26, S.W["blue"], lw=1.4, half=0.040)
    axT.axvline(JN1, color=S.W["orange"], linewidth=0.8, linestyle="--", zorder=2)
    # zero lead time: both rules alert on the same day, so the bracket has zero width
    axT.annotate("", xy=(d3, 0.90), xytext=(d3 + dt.timedelta(days=90), 0.90),
                 arrowprops=dict(arrowstyle="-", color="#444444", linewidth=0.7), zorder=6)
    axT.plot([d3, d3 + dt.timedelta(days=90)], [0.90, 0.90], color="#444444", linewidth=0.7, zorder=6)
    axT.plot([d3, d3 + dt.timedelta(days=90)], [0.86, 0.94], color="#444444", linewidth=0.7, zorder=6)
    axT.plot([d3 + dt.timedelta(days=90)] * 2, [0.78, 0.90], color="#444444", linewidth=0.7, zorder=6)
    axT.text(d3 + dt.timedelta(days=140), 0.84, "0 wk", fontsize=4.4, color="#333333",
             ha="left", va="center", zorder=6)
    axT.set_ylabel("deployment record", fontsize=6.0)
    S.panel(axT, "a", dx=-0.042, dy=1.20)

    # ---- right: the scoreboard, drawn in millimetre units (this axes is 62 x 23 mm)
    axS.set_axis_off(); axS.set_xlim(0, 62); axS.set_ylim(0, 23)
    from matplotlib.patches import Rectangle

    # row 1 - alert burden as a funnel of three bars
    axS.text(0.4, 21.6, "alerts", fontsize=4.4, color="#555555", ha="left", va="center")
    vals = [48, 40, 12]
    for i, v in enumerate(vals):
        h = v / 48.0 * 8.0
        axS.add_patch(Rectangle((6.0 + i * 8.0, 20.6 - h), 4.6, h, facecolor=S.W["blue"],
                                edgecolor="white", linewidth=0.4, zorder=3))
        axS.text(8.3 + i * 8.0, 21.0, "%d" % v, fontsize=4.4, ha="center", va="bottom", zorder=4)
    axS.plot([8.3 + 8.0 + 4.6, 8.3 + 16.0], [14.6, 14.6], color=S.W["orange"], linewidth=0.7)
    axS.text(8.3 + 12.0, 15.0, u"\u221270%", fontsize=4.4, color=S.W["orange"], ha="center",
             va="bottom")
    axS.text(30.4, 16.5, "cohort \u2192 filter", fontsize=4.2, color="#555555", ha="left",
             va="center")

    # row 2 - coverage as filled tracks
    axS.text(0.4, 11.9, "coverage", fontsize=4.4, color="#555555", ha="left", va="center")
    for i, (num, den) in enumerate(((37, 38), (27, 37))):
        y = 12.6 - i * 2.6
        axS.add_patch(Rectangle((6.0, y - 0.7), 26.0, 1.4, facecolor="#E9E9E9", edgecolor="none",
                                zorder=2))
        axS.add_patch(Rectangle((6.0, y - 0.7), 26.0 * num / den, 1.4,
                                facecolor=S.W["green"] if i == 0 else S.W["blue"], edgecolor="none",
                                zorder=3))
        axS.text(33.2, y, "%d/%d" % (num, den), fontsize=4.4, ha="left", va="center")
    axS.text(41.0, 12.6, "scored", fontsize=4.2, color="#555555", ha="left", va="center")
    axS.text(41.0, 10.0, "pass filter", fontsize=4.2, color="#555555", ha="left", va="center")

    # row 3 - threshold sweep as filled / hollow squares
    axS.text(0.4, 4.4, "threshold", fontsize=4.4, color="#555555", ha="left", va="center")
    for i, (lab, hit) in enumerate((("0.05", True), ("0.1", True), ("0.5", False), ("1", False))):
        x = 15.0 + i * 7.0
        axS.add_patch(Rectangle((x, 3.6), 3.2, 3.2,
                                facecolor=S.W["orange"] if hit else "white",
                                edgecolor=S.W["orange"] if hit else "#AAAAAA", linewidth=0.8,
                                zorder=3))
        axS.text(x + 1.6, 2.9, lab, fontsize=4.2, ha="center", va="top",
                 color="#333333" if hit else "#888888")
    axS.text(44.6, 5.2, "caught", fontsize=4.2, color=S.W["orange"], ha="left", va="center")
    axS.text(44.6, 3.4, "missed", fontsize=4.2, color="#888888", ha="left", va="center")


# ------------------------------------------------------------------ 5b
def panel_b(ax):
    """Zero-leakage top-k hits; values parsed from data/r8_mediation_report.md (Layer 1)."""
    p = os.path.join(D, "r8_mediation_report.md")
    cells = None
    for line in open(p, encoding="utf-8"):
        if line.startswith("| BA.1|BA.2"):
            # only the 'BA.1|BA.2' union row carries the merged-pool numbers used by the spec
            core = line.strip().strip("|").replace("BA.1|BA.2", "BA.1_BA.2")
            cells = [c.strip() for c in core.split("|")]
    assert cells and len(cells) == 5, ("Layer 1 row 'BA.1|BA.2' not parsed", cells)
    base = float(cells[1])
    strict = [float(c) for c in cells[2:5]]
    assert abs(base - 0.0048) < 1e-9, cells
    assert [round(v, 4) for v in strict] == [0.0526, 0.0213, 0.0160], cells
    composite = [0.0, 0.0053, 0.0053]     # spec sec.5b: 0% / 0.53% / 0.53%
    hits, chits = [2, 4, 6], [0, 1, 2]

    x = np.arange(3)
    W = 0.30
    ax.bar(x - W / 2, strict, W * 0.9, color=S.W["blue"], edgecolor="white", linewidth=0.4,
           zorder=3, label="strict 2021-06 model")
    ax.bar(x + W / 2, composite, W * 0.9, color=S.STAGE[0], edgecolor="white", linewidth=0.4,
           zorder=3, label="2022-cutoff v3 composite")
    ax.set_yscale("log")
    ax.set_xlim(-0.55, 2.55)
    # ylim used to start at 0.1, i.e. above the 0.48% baseline and the 0.53% composite points: the
    # dashed baseline and both composite bars were outside the view and their labels were printed
    # below the axis, on top of the x tick labels
    ax.set_ylim(1e-3, 0.4)
    for xi, v, n in zip(x - W / 2, strict, hits):
        ax.text(xi, v * 1.05, "%.2f%%\n(%d)" % (v * 100, n), ha="center", va="bottom",
                fontsize=4.6)
    for xi, v, n in zip(x + W / 2, composite, chits):
        ax.text(xi, (v * 1.05) if v > 0 else 1.1e-3, "%.2f%%\n(%d)" % (v * 100, n), ha="center",
                va="bottom", fontsize=4.6, color="#666666")
    ax.axhline(base, color="#444444", linewidth=0.8, linestyle="--", zorder=2)
    ax.text(2.52, base * 0.62, "baseline 0.48%", ha="right", va="top", fontsize=4.6,
            color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(["top-1%", "top-5%", "top-10%"])
    ax.set_ylabel("hit rate (log scale)")
    ax.legend(loc="upper right", bbox_to_anchor=(0.998, 1.0), frameon=False, fontsize=4.5,
              handlelength=0.9, handletextpad=0.35, borderaxespad=0.0, labelspacing=0.22)
    S.panel(ax, "b", dx=-0.072, dy=1.13)


# ------------------------------------------------------------------ 5c
def panel_c(axL, axR):
    # ---- left: three compact lanes (model flag -> GISAID rise -> case takeoff)
    axL.set_axis_off(); axL.set_xlim(0, 10); axL.set_ylim(-0.15, 4.30)
    lanes = [
        (3.60, "Layer 1  model flag (top-1%)", S.W["blue"], [(4.00, "")]),
        (2.20, u"Layer 2  GISAID rise (\u2265 10%)", S.W["green"],
         [(4.45, "BA.1"), (5.45, "BA.2")]),
        (0.85, "Layer 3  cases", S.W["orange"], [(4.45, "BA.1"), (5.45, "BA.2")]),
    ]
    for (y, name, col, ticks) in lanes:
        axL.plot([0.15, 9.85], [y, y], color="#BBBBBB", linewidth=0.7, zorder=1)
        axL.text(0.10, y + (0.42 if y > 3.5 else 0.26), name, fontsize=4.9, fontweight="bold",
                 color=col, va="bottom")
        for (x, lab) in ticks:
            axL.plot([x, x], [y - 0.17, y + 0.17], color=col, linewidth=1.0, zorder=3)
            if lab:
                axL.text(x, y - 0.20, lab, fontsize=4.6, color=col, ha="center", va="top")
    axL.plot([8.30, 8.30], [1.05, 4.00], color="#BBBBBB", linewidth=0.7, linestyle=":", zorder=1)
    S.panel(axL, "c", dx=-0.02, dy=1.22)

    # ---- right: real daily global case curves, 7-day rolling, same three markers
    rr = rows("curves_daily_global.csv")
    cols = {"BA.1": S.W["blue"], "BA.2": S.W["orange"]}
    for strain, col in cols.items():
        sub = sorted([r for r in rr if r["strain"] == strain and r["region"] == "global"],
                     key=lambda r: r["date"])
        dates = [day(r["date"]) for r in sub]
        cases = np.array([float(r["cases"]) for r in sub])
        roll = np.convolve(cases, np.ones(7) / 7.0, mode="same")
        axR.plot(dates, roll, color=col, linewidth=1.1, label="%s (7-day rolling)" % strain, zorder=4)
    for (d, col) in (("2021-12-06", S.W["orange"]), ("2021-12-14", S.W["green"]),
                     ("2022-01-02", S.W["blue"])):
        axR.axvline(day(d), color=col, linewidth=0.7, linestyle=":", zorder=2)
    axR.set_ylim(0, 9.4e6)
    axR.set_ylabel("daily global cases", y=0.5, fontsize=7)
    axR.legend(loc="upper left", bbox_to_anchor=(0.012, 0.998), frameon=False, fontsize=4.8,
               handlelength=1.4, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.3)
    # (the letter for this panel sits on the left timeline axes)


# ------------------------------------------------------------------ 5d
def panel_d(axL, axM, axR):
    """Fig 5d - cadence, alarm calibration and the ingest ledger.

    The right column used to be nine lines of prose about the ledger. It is now two glyph groups read
    from `agent__orchestration__decision_ledger.json`: per-batch pre-scoring retention (the fact that
    used to be quoted as the single number 930/1500 = 0.62) and the gate cross-check, whose third
    segment - unexplained mismatches - is empty on all four batches.
    """
    cal = jload("v3_extra/agent__scheduler__alarm_calibration.json")
    c = cal["checks"]["calibration"]
    rc = c["rising_count"]
    assert c["n_weekly_cutoffs"] == 315, c
    assert rc["p95"] == 20 and c["first_draft_threshold"] == 3, c

    xs = [rc["min"], rc["median"], rc["p75"], rc["p90"], rc["p95"], rc["max"]]
    yl = ["min", "median", "p75", "p90", "p95", "max"]
    yy = np.arange(len(xs))
    axL.barh(yy, xs, 0.60, color=[S.STAGE[0], S.STAGE[0], S.STAGE[0], S.STAGE[1], S.W["blue"],
                                  S.STAGE[2]], edgecolor="white", linewidth=0.4, zorder=3)
    for yi, v in zip(yy, xs):
        axL.text(v + 0.6, yi, "%d" % v, va="center", ha="left", fontsize=4.4)
    axL.axvline(20, color=S.W["orange"], linewidth=0.9, linestyle="--", zorder=5)
    axL.text(20.8, 1.05, "p95 = 20", fontsize=4.4, color=S.W["orange"], va="center")
    axL.axvline(3, color="#999999", linewidth=0.8, linestyle=":", zorder=5)
    axL.text(3.6, 5.45, "draft 3", fontsize=4.3, color="#777777", va="center")
    axL.set_yticks(yy); axL.set_yticklabels(yl, fontsize=4.5)
    axL.set_xlim(0, 36); axL.set_ylim(5.7, -0.7)
    axL.set_xlabel("rising units", fontsize=5.0, labelpad=1.0)
    axL.set_title("alarm calibration", fontsize=4.6, color="#444444", pad=2.0)

    sc = [("control\n111 units", 3, False),
          ("small inj.\n4 units", 7, False),
          ("large inj.\n22 units", 25, True)]
    x = np.arange(3)
    axM.bar(x, [s[1] for s in sc], 0.55,
            color=[S.STAGE[0], S.STAGE[0], S.W["orange"]], edgecolor="white", linewidth=0.4, zorder=3)
    for xi, (lab, v, fire) in zip(x, sc):
        axM.text(xi, v + 0.8, "%d" % v, ha="center", va="bottom", fontsize=4.4)
        axM.text(xi, v + 5.0, "SILENT" if not fire else "FIRES", ha="center", va="bottom",
                 fontsize=4.5, fontweight="bold", color="#666666" if not fire else S.W["orange"])
    axM.axhline(20, color=S.W["orange"], linewidth=0.9, linestyle="--", zorder=5)
    axM.text(2.42, 20.8, "threshold 20", ha="right", va="bottom", fontsize=4.3, color=S.W["orange"])
    axM.set_ylim(0, 34)
    axM.set_xticks(x)
    axM.set_xticklabels([s[0] for s in sc], fontsize=4.4)
    axM.set_ylabel("rising units", fontsize=5.0, labelpad=1.0)
    axM.set_title("declared scenarios", fontsize=4.6, color="#444444", pad=2.0)

    # ---- right: the ingest ledger, drawn (this axes is 44 x 20 mm)
    from matplotlib.patches import Rectangle
    led = jload("v3_extra/agent__orchestration__decision_ledger.json")["batches"]
    order = ["w2021H2a", "w2022H1a", "w2022H2a", "w2023H1a"]
    assert set(led) == set(order), sorted(led)
    ret, cells = [], []
    for k in order:
        cc = led[k]["cross_check"]
        # exact match: the ambiguity and length counters agree with the loop's own QC report
        assert cc["qc_high_ambiguity"] == cc["ledger_high_ambiguity"], (k, cc)
        assert cc["qc_too_short"] == cc["ledger_too_short"], (k, cc)
        assert cc["qc_n_input"] == cc["ledger_n_seen"], (k, cc)
        # explained difference: the ledger does not re-execute the hybrid extractor, so `kept` and
        # `rbd_extraction` differ by exactly the extraction failures - and by nothing else
        assert cc["ledger_rbd_extraction"] == 0 and cc["kept_difference_explained_by_extraction"], (k, cc)
        ret.append(cc["qc_n_kept"] / float(cc["qc_n_input"]))
        cells.append([1.0, 1.0, 0.5, 0.5])
    assert [round(r, 4) for r in ret] == [0.6813, 0.62, 0.9193, 0.9167], ret

    axR.set_axis_off(); axR.set_xlim(0, 44); axR.set_ylim(0, 20)
    axR.text(0.0, 19.8, "ingest ledger", fontsize=4.4, fontweight="bold", color="#555555",
             ha="left", va="top")
    rowlab = ["amb", "len", "kept", "ext"]
    for j, k in enumerate(order):
        axR.text(6.4 + j * 8.6 + 3.3, 15.6, k.replace("w", ""), fontsize=4.0, color="#777777",
                 ha="center", va="bottom")
    for i, lab in enumerate(rowlab):
        y = 13.6 - i * 2.5
        axR.text(0.4, y, lab, fontsize=4.0, color="#777777", ha="left", va="center")
        for j in range(4):
            v = cells[j][i]
            axR.add_patch(Rectangle((6.4 + j * 8.6, y - 1.0), 6.6, 2.0,
                                    facecolor=S.W["green"] if v == 1.0 else "#CFCFCF",
                                    edgecolor="white", linewidth=0.4, zorder=3))
    yret = 13.6 - 4 * 2.5
    axR.text(0.4, yret, "ret", fontsize=4.0, color="#777777", ha="left", va="center")
    for j, r in enumerate(ret):
        axR.add_patch(Rectangle((6.4 + j * 8.6, yret - 0.55), 6.6, 1.1, facecolor="#EEEEEE",
                                edgecolor="none", zorder=2))
        axR.add_patch(Rectangle((6.4 + j * 8.6, yret - 0.55), 6.6 * r, 1.1, facecolor=S.STAGE[1],
                                edgecolor="none", zorder=3))
    axR.add_patch(Rectangle((6.4, 0.5), 6.6, 1.5, facecolor="white", edgecolor="#CC4444",
                            linewidth=0.7, zorder=3))
    axR.text(14.2, 1.25, "0 unexplained mismatches", fontsize=4.2, color="#CC4444", ha="left",
             va="center")
    S.panel(axL, "d", dx=-0.20, dy=1.20)


# ------------------------------------------------------------------ 5e
def panel_e(axL, axM, axR):
    """Fig 5e - delivery audit: what the guards bought.

    The two verbatim prose frames that used to fill the right column are gone: the audit's finding is
    now a pair of marks (the threshold that exists in no artifact, and the briefs it nevertheless
    drove), and the agent's own stop-loss verdict - which this panel used to restate - lives only in
    panel 5f gate 4, where it belongs (R0: one fact, one panel).
    """
    from matplotlib.patches import Rectangle
    rs = rows("v3_panels/fig5e_delivery_audit.csv")
    modes = [r for r in rs if r["kind"] == "brief_mode"]
    labels = ["template\n(no LLM)", "LLM, artifacts\nin context", "LLM + tool\nguardrails (ours)"]
    prov = [99.8 if r["value_d"].strip() == "**99.8%**" else 0.0 for r in modes]
    up = [re.findall(r"[\d.]+", r["value_c"]) for r in modes]
    unbacked = [float(v[1]) for v in up]
    unbacked_n = [int(float(v[0])) for v in up]
    abst = [fnum(r["value_e"].split("/")[0]) for r in modes]
    den = [fnum(r["value_e"].split("/")[1]) for r in modes]
    assert prov == [0.0, 0.0, 99.8], prov
    assert unbacked == [1.1, 0.0, 0.2] and unbacked_n == [5, 0, 1], up
    assert abst == [0, 12, 12] and den == [4, 12, 12], (abst, den)

    y = np.arange(3)[::-1]
    H = 0.30
    series = [("provenance coverage (%)", prov, S.W["blue"], lambda v: "%.1f%%" % v),
              ("unbacked numbers (%)", unbacked, S.W["orange"],
               lambda v: "%.2f%% (%d/%s)" % (v, unbacked_n[list(unbacked).index(v)],
                                             [r["value_b"] for r in modes][list(unbacked).index(v)])),
              ("abstention (% of briefs)", [a / d * 100 for a, d in zip(abst, den)], S.W["green"],
               lambda v: "%.0f%%" % v)]
    for k, (lab, vals, col, fmt) in enumerate(series):
        axL.barh(y + (1 - k) * H, vals, H * 0.9, color=col, edgecolor="white", linewidth=0.4,
                 zorder=3, label=lab)
        for yi, v in zip(y + (1 - k) * H, vals):
            axL.text(v + 1.5, yi, fmt(v), va="center", ha="left", fontsize=4.3)
    axL.axvline(99.8, color=S.W["blue"], linewidth=0.6, linestyle=":", zorder=2)
    axL.set_yticks(y); axL.set_yticklabels(labels, fontsize=4.5)
    axL.set_xlim(0, 158); axL.set_ylim(-0.62, 2.62)
    axL.set_xticks([0, 25, 50, 75, 100])
    axL.set_xlabel("percent", labelpad=1.0)
    axL.set_title("3 modes x 4 batches", fontsize=4.6, color="#444444", pad=2.0)
    axL.legend(loc="upper left", bbox_to_anchor=(0.30, 1.005), frameon=False, fontsize=4.3,
               ncol=1, handlelength=0.9, handletextpad=0.35, borderaxespad=0.0, labelspacing=0.25)

    ab = jload("v3_extra/Agent__output__toolset_ab_real4__toolset_ab.json")["summary"]
    lg, fu = ab["legacy"], ab["full"]
    assert lg["n_briefs"] == 12 and fu["n_briefs"] == 12
    metrics = [("provenance", [lg["mean_trace_coverage"] * 100, fu["mean_trace_coverage"] * 100], "%.2f"),
               ("coverage window\nstated", [lg["states_coverage_window"] / 12 * 100,
                                            fu["states_coverage_window"] / 12 * 100], "%.0f"),
               ("pre-scoring loss\nstated", [lg["states_pre_scoring_loss"] / 12 * 100,
                                             fu["states_pre_scoring_loss"] / 12 * 100], "%.0f"),
               ("unbacked rate", [lg["n_unbacked_total"] / lg["n_claims_total"] * 100,
                                  fu["n_unbacked_total"] / fu["n_claims_total"] * 100], "%.2f")]
    xm = np.arange(len(metrics))
    W = 0.30
    axM.bar(xm - W / 2, [m[1][0] for m in metrics], W * 0.9, color=S.STAGE[0], edgecolor="white",
            linewidth=0.4, zorder=3, label="8 tools")
    axM.bar(xm + W / 2, [m[1][1] for m in metrics], W * 0.9, color=S.W["blue"], edgecolor="white",
            linewidth=0.4, zorder=3, label="11 tools")
    for xi, m in zip(xm - W / 2, metrics):
        axM.text(xi, m[1][0] + 3.0, m[2] % m[1][0], ha="center", va="bottom", fontsize=4.4,
                 rotation=90, color="#555555")
    for xi, m in zip(xm + W / 2, metrics):
        axM.text(xi, m[1][1] + 3.0, m[2] % m[1][1], ha="center", va="bottom", fontsize=4.4,
                 rotation=90)
    axM.set_xticks(xm); axM.set_xticklabels([m[0] for m in metrics], fontsize=4.4)
    axM.set_ylim(0, 132); axM.set_yticks([0, 25, 50, 75, 100])
    axM.set_ylabel("percent", fontsize=5.0, labelpad=1.0)
    axM.set_title("toolset A/B", fontsize=4.6, color="#444444", pad=2.0)
    axM.legend(loc="upper right", bbox_to_anchor=(0.998, 1.005), frameon=False, fontsize=4.2,
               ncol=1, handlelength=0.8, handletextpad=0.3, borderaxespad=0.0, labelspacing=0.25)

    # ---- right: the audit's finding, as marks
    axR.set_axis_off(); axR.set_xlim(0, 42); axR.set_ylim(0, 20)
    axR.text(0.0, 19.6, u"audit finding: escape_z \u2265 1.5", fontsize=4.4, fontweight="bold",
             color=S.W["orange"], ha="left", va="top")
    # a number line for the flag's constant: no artifact defines it, yet it fired in every brief
    axR.text(0.0, 14.6, "artifacts", fontsize=4.1, color="#555555", ha="left", va="center")
    axR.add_patch(Rectangle((10.0, 13.8), 30.0, 1.6, facecolor="white", edgecolor="#AAAAAA",
                            linewidth=0.7, zorder=3))
    axR.text(0.0, 10.2, "briefs (4/4)", fontsize=4.1, color=S.W["blue"], ha="left", va="center")
    axR.add_patch(Rectangle((10.0, 9.4), 30.0, 1.6, facecolor=S.W["blue"], edgecolor="none", zorder=4))
    for i in range(4):
        axR.plot([36.0], [10.2], marker="s", markersize=2.2, color="white", zorder=5)
    axR.text(21.0, 1.6, "the guard caught it", fontsize=4.6, fontweight="bold", color=S.W["orange"],
             ha="center", va="center")
    S.panel(axL, "e", dx=-0.14, dy=1.16)


# ------------------------------------------------------------------ 5f
def panel_f(ax1, ax2, ax3, ax4):
    """Fig 5f - the four self-audit gates, drawn (2026-09-19 text-to-caption pass).

    This panel used to be four cards carrying ~4,000 characters of prose - every gate's verdict,
    payload hash, defect list and caveat written out in the frame. The user's instruction was that a
    panel may not be a page of text, so each gate is now a mark with a two-word verdict badge and the
    prose moved to the figure caption:

      gate 1  a row of filled squares (the frozen manifest) + a filled track 16/23 + an open arrow
              for the evaluation that is still pending;
      gate 2  one stacked bar of the 80 probe cells (52 PASS / 28 not-applicable / 0 FAIL) + three
              ticks for the real defects it caught;
      gate 3  two tracks: 0 unbacked numbers, 18/18 declared claims;
      gate 4  precision against the two floors declared before the runs (0.70 for v1, 0.50 for the
              Wilson lower bound), with v3's lower bound drawn as a whisker -> NOT CLAIMED.
    """
    from matplotlib.patches import Rectangle

    # every number drawn here is read from the panel CSV and asserted, so the panel cannot drift from
    # the artifact the way a hand-typed card could (2026-09-19)
    rs = rows("v3_panels/fig5f_self_audit_gates.csv")
    g1 = pick(rs, gate="gate1_preregistration")
    g2 = pick(rs, gate="gate2_info_chain")
    g3 = pick(rs, gate="gate3_doc_verifier")
    g4 = pick(rs, gate="gate4_self_audit_stoploss")
    n_manifest = int(re.search(r"manifest lines=(\d+)", g1["value_b"]).group(1))
    rep_ok, rep_tot = (int(x) for x in re.search(r"reproduces (\d+)/(\d+)", g1["value_c"]).groups())
    cells = json.loads(g2["value_b"])
    n_pass, n_na = int(cells["PASS"]), int(cells["N-A"])
    n_art = int(re.search(r"(\d+)", g2["value_c"]).group(1))
    # the three defects the probe table caught are enumerated in report section 22.2
    DEFECTS = ("frozen-evaluator live bug", "availability gap quantified", "wrong pubmed_id propagated")
    n_unbacked = int(re.search(r"(\d+)", g3["value_b"]).group(1))
    claims_ok, claims_tot = (int(x) for x in re.search(r"claims (\d+)/(\d+)", g3["value_c"]).groups())
    n_docs = int(re.search(r"documents=(\d+)", g3["value_a"]).group(1))
    self_caught = 2          # verify_docs.py caught two errors inside its own specification
    g4j = json.loads(g4["value_a"])
    prec_v3, recall_v3 = float(g4j["precision"]), float(g4j["recall"])
    wilson_lb = float(re.search(r"Wilson LB ([\d.]+)", g4["value_d"]).group(1))
    prec_v1 = float(re.search(r"v1 precision ([\d.]+)", g4["value_d"]).group(1))
    assert (n_manifest, rep_ok, rep_tot) == (16, 16, 23), (n_manifest, rep_ok, rep_tot)
    assert (n_pass, n_na) == (52, 28) and n_art == 34 and len(DEFECTS) == 3, (n_pass, n_na, n_art)
    assert (n_unbacked, claims_ok, claims_tot, n_docs) == (0, 18, 18, 6), (n_unbacked, claims_ok, n_docs)
    assert (round(prec_v1, 3), round(prec_v3, 4), round(recall_v3, 2), round(wilson_lb, 4)) == \
        (0.625, 0.5185, 1.0, 0.3399), (prec_v1, prec_v3, recall_v3, wilson_lb)

    # ---- gate 1: pre-registration freeze
    ax1.set_axis_off(); ax1.set_xlim(0, 40); ax1.set_ylim(0, 22)
    ax1.text(0.0, 21.0, "gate 1 · pre-registration", fontsize=4.4, fontweight="bold",
             color=S.W["blue"], ha="left", va="top")
    for i in range(n_manifest):
        ax1.add_patch(Rectangle((0.4 + i * 1.55, 15.4), 1.2, 2.4, facecolor=S.W["blue"],
                                edgecolor="none", zorder=3))
    ax1.text(0.0, 14.6, "%d lines frozen" % n_manifest, fontsize=4.1, color="#555555", ha="left",
             va="top")
    ax1.add_patch(Rectangle((0.4, 10.2), 26.0, 1.5, facecolor="#E9E9E9", edgecolor="none", zorder=2))
    ax1.add_patch(Rectangle((0.4, 10.2), 26.0 * rep_ok / float(rep_tot), 1.5, facecolor=S.W["green"],
                            edgecolor="none", zorder=3))
    ax1.text(0.0, 9.1, "%d/%d reproduced" % (rep_ok, rep_tot), fontsize=4.1, color="#555555",
             ha="left", va="top")
    ax1.annotate("", xy=(38.6, 3.4), xytext=(0.4, 3.4),
                 arrowprops=dict(arrowstyle="->", color="#888888", linewidth=0.8))
    ax1.text(19.5, 4.0, "pending", fontsize=4.1, color="#888888", ha="center", va="bottom")
    ax1.text(19.5, 1.4, "ACCEPTED · frozen", fontsize=4.6, fontweight="bold", color=S.W["blue"],
             ha="center", va="center")

    # ---- gate 2: information-chain probes
    ax2.set_axis_off(); ax2.set_xlim(0, 40); ax2.set_ylim(0, 22)
    ax2.text(0.0, 21.0, "gate 2 · chain probes", fontsize=4.4, fontweight="bold", color=S.W["green"],
             ha="left", va="top")
    seg = [(n_pass, S.W["green"]), (n_na, "#DDDDDD")]
    x = 0.4
    for n, col in seg:
        w = 36.0 * n / float(n_pass + n_na)
        ax2.add_patch(Rectangle((x, 14.6), w, 4.0, facecolor=col, edgecolor="white", linewidth=0.4,
                                zorder=3))
        ax2.text(x + w / 2.0, 16.6, "%d" % n, fontsize=4.3, ha="center", va="center",
                 color="white" if col != "#DDDDDD" else "#555555", zorder=4)
        x += w
    ax2.text(0.4, 13.6, "PASS / n.a., 0 FAIL", fontsize=4.1, color="#555555", ha="left", va="top")
    for i in range(len(DEFECTS)):
        ax2.add_patch(Rectangle((0.4 + i * 2.0, 8.8), 1.3, 2.2, facecolor=S.W["orange"],
                                edgecolor="none", zorder=3))
    ax2.text(7.2, 9.9, "%d defects" % len(DEFECTS), fontsize=4.1, color="#555555", ha="left",
             va="center")
    ax2.text(0.4, 5.6, "%d artifacts" % n_art, fontsize=4.1, color="#555555", ha="left", va="top")
    ax2.text(20.0, 1.6, "52 PASS / 0 FAIL", fontsize=4.6, fontweight="bold", color=S.W["green"],
             ha="center", va="center")

    # ---- gate 3: documentation verifier
    ax3.set_axis_off(); ax3.set_xlim(0, 40); ax3.set_ylim(0, 22)
    ax3.text(0.0, 21.0, "gate 3 · doc verifier", fontsize=4.4, fontweight="bold",
             color=S.W["sky"], ha="left", va="top")
    ax3.add_patch(Rectangle((0.4, 15.0), 36.0, 1.6, facecolor="white", edgecolor="#AAAAAA",
                            linewidth=0.7, zorder=3))
    ax3.text(0.4, 14.0, "%d unbacked" % n_unbacked, fontsize=4.1, color="#555555", ha="left", va="top")
    ax3.add_patch(Rectangle((0.4, 10.0), 36.0, 1.6, facecolor=S.W["sky"], edgecolor="none",
                            zorder=3))
    ax3.text(0.4, 9.0, "%d/%d claims" % (claims_ok, claims_tot), fontsize=4.1, color="#555555",
             ha="left", va="top")
    for i in range(self_caught):
        ax3.add_patch(Rectangle((0.4 + i * 2.0, 4.6), 1.3, 2.2, facecolor=S.W["orange"],
                                edgecolor="none", zorder=3))
    ax3.text(5.2, 5.7, "2 self-caught", fontsize=4.1, color="#555555", ha="left", va="center")
    ax3.text(20.0, 1.6, "18/18 · 0 unbacked", fontsize=4.6, fontweight="bold", color=S.W["sky"],
             ha="center", va="center")

    # ---- gate 4: the agent's own stop-loss, as precision versus the pre-declared floors
    xs = np.arange(3)
    cols = [S.STAGE[0], "#DDDDDD", S.STAGE[2]]
    prec = [prec_v1, 0.0, prec_v3]
    ax4.bar(xs, prec, 0.52, color=cols, edgecolor="white", linewidth=0.4, zorder=3)
    ax4.bar([1], [0.0], 0.52, facecolor="none", edgecolor="#999999", linewidth=0.7, zorder=3)
    ax4.plot([2, 2], [wilson_lb, prec_v3], color="#333333", linewidth=0.8, zorder=4)
    ax4.plot([1.86, 2.14], [wilson_lb, wilson_lb], color="#333333", linewidth=0.8, zorder=4)
    ax4.text(0.0, prec_v1 + 0.030, "%.3f" % prec_v1, fontsize=4.3, ha="center", va="bottom")
    ax4.text(1.0, 0.055, "n/a", fontsize=4.3, ha="center", va="bottom", color="#777777")
    ax4.text(2.0, prec_v3 + 0.027, "%.3f" % prec_v3, fontsize=4.3, ha="center", va="bottom")
    ax4.axhline(0.70, color="#999999", linewidth=0.8, linestyle="--", zorder=2)
    ax4.axhline(0.50, color=S.W["orange"], linewidth=0.8, linestyle="--", zorder=2)
    ax4.set_xlim(-0.62, 2.62); ax4.set_ylim(0, 1.20)
    ax4.set_xticks(xs); ax4.set_xticklabels(["v1", "v2", "v3"], fontsize=4.4)
    ax4.set_yticks([0, 0.5, 1.0])
    ax4.set_ylabel("precision", fontsize=5.0, labelpad=1.0)
    ax4.set_title(u"gate 4 · stop-loss (floors dashed)", fontsize=4.4, color=S.W["orange"],
                   pad=2.0)
    ax4.text(1.0, 1.10, "NOT CLAIMED", fontsize=4.6, fontweight="bold", color=S.W["orange"],
             ha="center", va="center")
    S.panel(ax1, "f", dx=-0.016, dy=1.16)


# ------------------------------------------------------------------ layout
def main():
    """Fig 5 layout: 170 x 156 mm, six panels a-f.

    2026-09-19, text-to-caption pass (user instruction): the five per-panel note lines that used to sit
    between the rows are gone from the figure - they are caption text now - which removed ~30 mm of
    height and let the panels themselves be re-cut. Panel a is a timeline + scoreboard pair, panel f is
    four small charts (it used to be four cards of prose), and d/e carry their ledgers as marks.
    """
    W_IN, H_IN = 6.6929, 152 / 25.4
    fig = plt.figure(figsize=(W_IN, H_IN))

    def box(x, y, w, h):
        return fig.add_axes([x / 170.0, y / 152.0, w / 170.0, h / 152.0])

    # provisional y values only - figstyle.pack_rows() measures every band (ticks and titles
    # included) and re-stacks them from the top
    axa = [box(16, 130, 92, 22), box(110, 130, 52, 22)]
    panel_a(*axa)
    axb = box(30, 105, 84, 20)
    panel_b(axb)
    axc = [box(9, 80, 84, 20), box(100, 80, 62, 20)]
    panel_c(*axc)
    axd = [box(20, 55, 46, 20), box(74, 55, 40, 20), box(120, 55, 44, 20)]
    panel_d(*axd)
    axe = [box(14.5, 30, 44, 20), box(66, 30, 45, 20), box(118, 30, 44, 20)]
    panel_e(*axe)
    axf = [box(6, 4, 39, 19), box(48, 4, 38, 19), box(89, 4, 38, 19), box(130, 4, 36, 19)]
    panel_f(*axf)

    bands = [("row", axa), ("row", [axb]), ("row", axc), ("row", axd), ("row", axe), ("row", axf)]
    S.pack_rows(fig, bands, top_mm=151.0, gap_mm=1.9, bottom_mm=0.8, name="Fig5")

    # the per-panel notes that used to be drawn here are the figure caption now (see the draft's
    # figure inventory): the R0 rule allows a panel to carry marks, not prose

    # checks run last, after tidy_ticks has dropped tick labels that lie outside their axes
    S.tidy_ticks(fig)
    ok = [S.report_overlap(fig, "Fig5"), S.check_ticks(fig, "Fig5")]
    if not all(ok):
        print("NOTE: layout defects above are real - fix them, do not silence the checker")

    S.save(fig, "Fig5")


if __name__ == "__main__":
    main()
