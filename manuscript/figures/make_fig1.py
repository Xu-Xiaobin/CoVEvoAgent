#!/usr/bin/env python3
"""Fig 1 draft figure (v5 layout, 4 panels a-d): framework - two-stage flow - within-target primary
metrics - trustworthiness audit.
Data: data/v3_panels/fig1c_per_target.csv, data/v4_panels/fig1f_trust_audit.csv (+ numbers locked by the spec).
Reads data/ only, writes figs_example/ only."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import figstyle as S

# ---------------------------------------------------------------- 1a framework
def panel_a(ax):
    ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    layers = [
        ("Data discipline", S.W["sky"], [
            "17.44M GISAID spikes -> eight-step QC -> 2,661,994 window RBDs",
            "split by sequence ID: train 968,154 | time_val 1,171,305 | test 522,535",
        ]),
        ("Prediction engine", S.W["blue"], [
            "ESM2-650M + LoRA DAPT (MLM, r=8, 0.93% trainable) -> v3 SFT",
            "paired WT/mutant, 8-path fusion, 14 features -> per-assay head",
        ]),
        ("Validation (strict extrapolation)", S.W["green"], [
            "position-holdout + zero-leakage windows + one lockbox fold (Fig 1d)",
            "evolution rho 0.152 (2022-12) / 0.005-0.057 earlier; serology 0.606 | 0.885",
        ]),
        ("Monitoring loop (defensive)", S.W["orange"], [
            "ingest -> score -> map -> rank -> report; prevalence-only alerts on the same date",
            "measured contribution: 70% fewer false alerts (40 -> 12); no sequence generation",
        ]),
    ]
    # gap 0.95, not 1.15: at 1.15 the third layer's box ran 0.01 axes-units below the bottom of the
    # panel (the text_box helper reports that as a WARN rather than hiding it)
    y = 9.8
    for title, col, lines in layers:
        y_next = S.text_box(ax, 0.15, y, 9.7, lines, title=title, color=col, fontsize=5.2, title_size=6.4)
        if y_next > 0.1:
            from matplotlib.patches import FancyArrowPatch
            ax.add_patch(FancyArrowPatch((3.2, y_next - 0.06), (3.2, y_next - 0.38), arrowstyle="-|>",
                                         mutation_scale=7, linewidth=0.7, color=S.W["grey"]))
        y = y_next - 0.95
    S.panel(ax, "a", dx=0.0, dy=1.06)

# ---------------------------------------------------------------- 1b two-stage flow
def panel_b(ax):
    ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    from matplotlib.patches import FancyArrowPatch
    S.panel(ax, "b", dx=0.06, dy=1.06)
    y = 9.7
    y = S.text_box(ax, 0.15, y, 9.7,
                   ["no gradient in either stage; only adapters, fusion, features and heads are trained"],
                   title="frozen backbone: ESM2-650M (33 layers)   [blue = trainable | grey = frozen]", color=S.W["grey"],
                   fontsize=5.0, title_size=6.2, facecolor="#F2F2F2")
    top2 = y - 0.85
    b1 = S.text_box(ax, 0.15, top2, 4.7, [
        "LoRA on q / k / v / dense (r=8, alpha=16)",
        "0.93% trainable; MLM on 968,154 RBDs",
        "8,000 steps, eff. batch 128, 4xH100",
    ], title="Stage 1 - DAPT", color=S.W["blue"], fontsize=4.9, title_size=6.1)
    b2 = S.text_box(ax, 5.15, top2, 4.7, [
        "LoRA continued from the DAPT adapter",
        "+ new parts: paired WT/mutant input,",
        "8-path fusion, 14 features, embeddings",
    ], title="Stage 2 - v3 SFT", color=S.W["blue"], fontsize=4.9, title_size=6.1)
    ax.add_patch(FancyArrowPatch((4.90, top2 - 0.75), (5.15, top2 - 0.75), arrowstyle="-|>",
                                 mutation_scale=7, linewidth=0.7, color=S.W["grey"]))
    y3 = min(b1, b2) - 0.95
    S.text_box(ax, 0.15, y3, 9.7, [
        "Huber regression (deployed score) + focal classification + pairwise ranking",
        "outputs: ACE2 binding | RBD expression | LY-CoV1404 escape",
        "note: rank_on_reg recipe = Stage A-prime (Fig 4d), not the deployed v3",
    ], title="three heads per assay", color=S.W["green"], fontsize=4.9, title_size=6.1)


# ---------------------------------------------------------------- 1c per-target
def panel_c(ax):
    hdr, rows = S.read_csv("v3_panels/fig1c_per_target.csv")
    idx = {k: i for i, k in enumerate(hdr)}
    assays = ["ACE2_binding", "RBD_expression", "LY_CoV1404_escape"]
    labels = {"ACE2_binding": "ACE2 binding", "RBD_expression": "RBD expression", "LY_CoV1404_escape": "LY-CoV1404 escape"}
    targets = ["Omicron_BA1", "Omicron_BA2", "Wuhan_Hu_1"]
    tlab = {"Omicron_BA1": "BA.1", "Omicron_BA2": "BA.2", "Wuhan_Hu_1": "Wuhan-Hu-1"}
    # ONE protocol, ONE artifact (2026-09-18): every bar is the R1c no-prior retrain. The hatched
    # with-prior bars were removed - that column is the deployed/Stage A' run, whose escape values
    # (0.310/0.118/0.118) are Fig 4d's first ladder rung, and one fact must not be drawn twice.
    x = np.arange(len(assays)); w = 0.26
    for k, t in enumerate(targets):
        vals = []
        for a in assays:
            r = next(r for r in rows if r[0] == a and r[1] == t)
            vals.append(float(r[idx["spearman_primary_no_prior"]]))
        pos = x + (k - 1) * w
        ax.bar(pos, vals, w * 0.92, color=S.STAGE[k], edgecolor="white", linewidth=0.4, label=tlab[t], zorder=3)
        for xi, v in zip(pos, vals):
            if v > 0.45:
                ax.text(xi, v - 0.012, "%.3f" % v, ha="center", va="top", fontsize=5.0,
                        rotation=90, color="white")
            else:
                ax.text(xi, v + 0.012, "%.3f" % v, ha="center", va="bottom", fontsize=5.0, rotation=90)
    macro = {r[0]: float(r[idx["spearman_primary_no_prior"]]) for r in rows if r[1] == "macro_average"}
    # single line: the two-line version reached 2.7 mm into the top of the row below (18f-ii)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s (macro %.2f)" % (labels[a], macro[a]) for a in assays], fontsize=5.2)
    ax.set_ylabel("within-target Spearman"); ax.set_ylim(0, 1.00)   # a 0.95 top made the locator
    # emit a "1.0" tick label outside the view, which matplotlib draws
    ax.axhline(0, color="#444444", linewidth=0.6)
    # the legend used to hang above the axes and printed itself across panel b's tick labels
    ax.legend(loc="upper center", bbox_to_anchor=(0.80, 0.97), frameon=False, ncol=1, fontsize=5.4)
    ax.text(0.045, 0.965, "primary = no-prior protocol; prior-carrying control = Fig 4d ladder start",
            transform=ax.transAxes, fontsize=5.0, color="#555555", ha="left", va="top")
    S.panel(ax, "c", dx=0.0, dy=1.06)

# ---------------------------------------------------------------- 1d trust audit
def panel_d(axs):
    hdr, rows = S.read_csv("v4_panels/fig1f_trust_audit.csv")
    idx = {k: i for i, k in enumerate(hdr)}
    def get(panel, metric, bg=None):
        out = [float(r[idx["value"]]) for r in rows
               if r[idx["panel"]] == panel and r[idx["metric"]] == metric and (bg is None or r[idx["background"]] == bg)]
        return out
    # f-i lockbox
    ax = axs[0]
    dev = [0.310, 0.118, 0.118]; lock = get("lockbox_single", "spearman_escape")
    tg = ["BA.1", "BA.2", "Wuhan"]
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, dev, w, color="#CCCCCC", edgecolor="white", linewidth=0.4, label="development set")
    ax.bar(x + w / 2, lock, w, color=S.W["blue"], edgecolor="white", linewidth=0.4, label="lockbox fold (evaluated once)")
    for xi, v in zip(x + w / 2, lock): ax.text(xi, v + 0.012, "%.3f" % v, ha="center", fontsize=5.4)
    for xi, v in zip(x - w / 2, dev):  ax.text(xi, v + 0.012, "%.3f" % v, ha="center", fontsize=5.4, color="#555555")
    ax.axhline(0.3, color=S.W["orange"], linewidth=0.8, linestyle=":")
    # "within-target Spearman" rotated is 2.6 mm wide and pushed the label 1.9 mm off the page
    ax.set_xticks(x); ax.set_xticklabels(tg); ax.set_ylabel("Spearman", fontsize=5.4)
    ax.set_ylim(0, 0.40)
    ax.legend(loc="upper left", frameon=False, fontsize=5.4, handlelength=1.2, borderaxespad=0.2)
    # the bottom row sits at y = 13 mm, so a note 0.34 axes-heights below it landed 10 mm off the page
    # each sub-chart of panel d identifies itself in its caption: Fig 1 has exactly four panels a-d
    # (spec v5 sec.1d), so they are i / ii / iii, never (d)(e)(f)
    ax.text(0.5, -0.20, "i  lockbox fold: mean 0.036 (22 cond.)",
            transform=ax.transAxes, fontsize=5.0, color="#555555", ha="center")
    S.panel(ax, "d", dx=-0.19, dy=1.10)
    # f-ii rolling-origin functional leg
    ax = axs[1]
    ors = ["2021-12-31", "2022-06-30"]
    ov = [0.671, 0.589]; bd = [0.512, 0.390]; ex = [0.570, 0.612]
    x = np.arange(2); w = 0.24
    for k, (vals, lab) in enumerate([(ov, "overall"), (bd, "binding"), (ex, "expression")]):
        pos = x + (k - 1) * w
        ax.bar(pos, vals, w * 0.9, color=S.STAGE[k], edgecolor="white", linewidth=0.4, label=lab)
        for xi, v in zip(pos, vals): ax.text(xi, v + 0.012, "%.2f" % v, ha="center", fontsize=5.2)
    ax.set_xticks(x); ax.set_xticklabels(ors); ax.set_ylim(0, 0.80)
    ax.set_ylabel("Spearman"); ax.legend(loc="upper right", frameon=False, fontsize=5.4, ncol=3, handlelength=1.1, borderaxespad=0.2, columnspacing=0.8)
    ax.text(0.5, -0.20, "ii  functional leg: no escape assay",
            transform=ax.transAxes, fontsize=5.0, color="#555555", ha="center")
    # f-iii conformal coverage
    ax = axs[2]
    groups = [("binding", [0.904, 0.889, 0.848]), ("expression", [0.947, 0.978, 0.972]), ("escape", [0.762, 0.926, 1.000])]
    xs, ys, cs = [], [], []
    cols = [S.W["blue"], S.W["green"], S.W["orange"]]
    for gi, (name, vals) in enumerate(groups):
        for vi, v in enumerate(vals):
            xs.append(gi + (vi - 1) * 0.22); ys.append(v); cs.append(cols[gi])
    ax.scatter(xs, ys, s=14, c=cs, zorder=3, edgecolor="white", linewidth=0.4)
    ax.axhline(0.90, color="#444444", linewidth=0.7, linestyle="--")
    ax.text(2.45, 0.906, "nominal 0.90", fontsize=5.2, ha="right")
    ax.annotate("0.762", (xs[6], ys[6]), textcoords="offset points", xytext=(4, -7), fontsize=5.2, color=S.W["orange"])
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups])
    # explicit ticks: the locator's 1.05 sat under the neighbouring panel's legend
    ax.set_ylim(0.70, 1.06); ax.set_yticks([0.70, 0.80, 0.90, 1.00]); ax.set_ylabel("coverage")
    ax.text(0.5, -0.20, "iii  split-conformal: 0.76-1.00 (mean 0.91)",
            transform=ax.transAxes, fontsize=5.0, color="#555555", ha="center")


def main():
    """Fig 1 layout: positioned precisely in inches (170 mm wide, 192 mm total height, room left for the caption).
    (a) framework schematic (full width) - (b) two-stage flow (full width) - (c) per-target primary metrics (full width) - (d-f) trustworthiness audit trio."""
    W_IN, H_IN = 6.6929, 192 / 25.4          # 170 mm x 192 mm
    fig = plt.figure(figsize=(W_IN, H_IN))

    def box(x_mm, y_mm, w_mm, h_mm):
        return fig.add_axes([x_mm / 170.0, y_mm / 192.0, w_mm / 170.0, h_mm / 192.0])

    panel_a(box(9, 142, 152, 44))
    panel_b(box(9, 97, 152, 40))
    panel_c(box(14, 60, 145, 32))
    dw = 45.0
    panel_d([box(12, 13, dw, 43), box(12 + dw + 6.0, 13, dw, 43),
             box(12 + 2 * (dw + 6.0), 13, dw, 43)])
    # checks run last, after tidy_ticks has dropped tick labels that lie outside their axes
    S.tidy_ticks(fig)
    ok = [S.report_overlap(fig, "Fig1"), S.check_ticks(fig, "Fig1")]
    if not all(ok):
        print("NOTE: layout defects above are real - fix them, do not silence the checker")

    # the 'draft layout for the illustrator' line that used to be drawn here is meta-
    # information, not figure content: it collided with the tick labels of the panels it was
    # meant to annotate, and it now lives in figs_example/README.md instead
    S.save(fig, "Fig1")

if __name__ == "__main__":
    main()
