"""Shared plotting style for figs_example (v5 layout draft figures).

Purpose: give `make_fig*.py` one shared journal-level style and output convention. **These are draft figures**:
- width follows the Genome Medicine full column of **170 mm**; every figure is written as both PNG (300 dpi) and PDF;
- fonts come from the **Liberation Sans** shipped inside the delivery package (= Arial equivalent), all English;
- colours use the Wong colour-blind-friendly palette; axis lines 0.6 pt, data lines 1.2 pt (> 0.25 pt lower bound);
- panel letters sit in the top-left corner, bold lowercase (a)(b)…, matching the panel numbering in `report/paper_figures_spec_v5.md`.
"""
import os
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
# In this release the drawing scripts and their data sit in the same directory
# (manuscript/figures/), so PKG is HERE rather than its parent.
PKG = HERE
DATA = os.path.join(PKG, "data")
FONTS = os.path.join(PKG, "fonts")

# ---- fonts (Liberation Sans embedded from the delivery package) ----
for f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
          "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf"):
    p = os.path.join(FONTS, f)
    if os.path.exists(p):
        fm.fontManager.addfont(p)
plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 7,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": None,        # keep the figure's own size (= exactly 170 mm wide)
    "pdf.fonttype": 42,          # TrueType embedding (the journal requires embedded fonts)
    "ps.fonttype": 42,
})

# ---- Wong colour-blind-friendly palette ----
W = dict(blue="#0072B2", orange="#D55E00", green="#009E73", pink="#CC79A7",
         yellow="#E69F00", sky="#56B4E9", grey="#999999", black="#000000")
STAGE = ("#BBBBBB", "#6BAED6", "#0072B2")       # raw -> DAPT -> v3 (light grey -> mid blue -> dark blue)
RAW, DAPT, V3 = STAGE

MM = 1 / 25.4
FIG_W = 170 * MM          # full column 170 mm = 6.6929 in
HALF_W = 85 * MM


def panel(ax, letter, dx=-0.16, dy=1.06):
    """Place the (a)(b)… panel letter in the axes' top-left corner (matching the spec's panel numbering)."""
    ax.text(dx, dy, "(%s)" % letter, transform=ax.transAxes,
            fontsize=8, fontweight="bold", va="top", ha="left")


def save(fig, name):
    """Write PNG (300 dpi) + PDF to disk; `name` is e.g. 'Fig2'."""
    png = os.path.join(HERE, name + ".png")
    pdf = os.path.join(HERE, name + ".pdf")
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    print("wrote %s (%d x %d px) + PDF" % (png, int(fig.get_figwidth() * 300), int(fig.get_figheight() * 300)))
    return png, pdf


def read_csv(path, comment="#"):
    """Read a v3_panels / v4_panels CSV (skipping the `#` comment lines) and return (header, rows)."""
    import csv
    p = path if os.path.isabs(path) else os.path.join(DATA, path)
    with open(p, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith(comment)]
    rdr = csv.reader(lines)
    rows = list(rdr)
    return rows[0], rows[1:]


def text_box(ax, x, y_top, w, lines, title=None, color="#0072B2", fontsize=5.6,
             title_size=7.0, pad=0.16, facecolor=None, gap=0.12, zorder=2):
    """Draw a height-adaptive text box and return **the box's bottom edge y** (data coordinates).

    Implementation notes (avoiding the two most common layout defects of schematic panels):
      1. render first, then measure each text object's true bounding box; the box is drawn around the
         **union of the two**, so the text never overflows it;
      2. the title is drawn above the body text, the gap between them taken from the measurements, so
         the two never collide;
      3. long lines wrap to the box width (character width measured by rendering).
    """
    import textwrap
    from matplotlib.patches import FancyBboxPatch
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    # wrap width: measure one character's pixel width -> how many characters this box fits
    probe = ax.text(x, y_top, "M" * 20, fontsize=fontsize, alpha=0)
    fig.canvas.draw()
    px_per_char = probe.get_window_extent(renderer=rend).width / 20.0
    axw = ax.get_window_extent(renderer=rend).width
    px_per_data = axw / (ax.get_xlim()[1] - ax.get_xlim()[0])
    probe.remove()
    max_chars = max(16, int((w - 2 * pad) * px_per_data * 0.97 / max(px_per_char, 1e-6)))
    wrapped = []
    for ln in lines:
        wrapped.extend(textwrap.wrap(ln, max_chars) or [""])
    cur = y_top
    objs = []
    if title:
        t = ax.text(x + pad, cur, title, fontsize=title_size, fontweight="bold", color=color,
                    va="top", ha="left", zorder=zorder + 1)
        fig.canvas.draw()
        bb = t.get_window_extent(renderer=rend).transformed(inv)
        objs.append(bb)
        cur = bb.y0 - gap
    body = ax.text(x + pad, cur, "\n".join(wrapped), fontsize=fontsize, va="top", ha="left",
                   linespacing=1.42, zorder=zorder + 1)
    fig.canvas.draw()
    bb2 = body.get_window_extent(renderer=rend).transformed(inv)
    objs.append(bb2)
    top = max(b.y1 for b in objs) + pad * 0.6
    bottom = min(b.y0 for b in objs) - pad * 0.6
    if facecolor is None:
        facecolor = color + "14"
    ax.add_patch(FancyBboxPatch((x, bottom), w, top - bottom, boxstyle="round,pad=0.02",
                                linewidth=0.8, edgecolor=color, facecolor=facecolor, zorder=zorder))
    # self-check: the text must stay inside the box and the box must not leave the axes (NaN/out-of-range shows up here)
    for bb in objs:
        if bb.y0 < bottom - 1e-6 or bb.y1 > top + 1e-6:
            print("WARN text_box: text escapes its box at (%.2f, %.2f) - lower the font or raise y_top" % (x, y_top))
    if bottom < 0.0:
        print("WARN text_box: box bottom %.2f < 0 for y_top=%.2f - content does not fit the axes" % (bottom, y_top))
    return bottom


def check_no_overlap(fig, tol=0.0):
    """After rendering, check whether the window bounding boxes of all visible texts and legends overlap
    pairwise (automatic QC for draft figures).

    Returns the list of overlapping pairs; an empty list = pass. Overlaps between text boxes
    (FancyBboxPatch) are not checked (adjacent boxes are allowed in schematic panels); only **text**
    colliding with text is checked, which is the most glaring layout defect.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = []
    for ax in fig.axes:
        for t in list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if t is not None and t.get_text().strip() and t.get_visible():
                items.append((t.get_text()[:26], t.get_window_extent(renderer=r), "text"))
        if ax.axison:
            for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
                if t.get_text().strip() and t.get_visible():
                    items.append((t.get_text()[:26], t.get_window_extent(renderer=r), "tick"))
        if ax.get_legend() is not None:
            items.append(("<legend>", ax.get_legend().get_window_extent(), "legend"))
    for t in fig.texts:
        if t.get_text().strip() and t.get_visible():
            items.append(("FIG:" + t.get_text()[:22], t.get_window_extent(renderer=r), "text"))
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][2] == "tick" and items[j][2] == "tick":
                continue          # neighbouring tick labels may touch; anything else may not
            a, b = items[i][1], items[j][1]
            if not (np.isfinite(a.x0) and np.isfinite(b.x0)):
                continue
            ox = min(a.x1, b.x1) - max(a.x0, b.x0) - tol
            oy = min(a.y1, b.y1) - max(a.y0, b.y0) - tol
            if ox > 1 and oy > 1:
                bad.append((items[i][0], items[j][0], round(ox, 1), round(oy, 1)))
    return bad


def report_overlap(fig, name):
    bad = check_no_overlap(fig)
    print("overlap check %s: %s" % (name, "PASS" if not bad else "FAIL (%d pairs)" % len(bad)))
    for b in bad[:8]:
        print("   ", b)
    return not bad


# NOTE: an earlier 3-argument `note(fig, text, y=...)` helper used to sit above this one and
# was shadowed by it (the later definition wins), so it was never reachable. It has been
# removed rather than left as dead code with a silently different signature.
def note(fig, x_mm, y_mm, w_mm, text, size=5.0, color="#444444", linespacing=1.25):
    """One panel note line, wrapped by measuring the rendered text. Draws with va="top" at
    (x_mm, y_mm) and returns (artist, height_mm). `w_mm` is the column the text may not exceed -
    fig.text does no wrapping of its own, and an unwrapped note silently runs off the 170 mm page."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    h_mm = fig.get_figheight() * 25.4
    t, lines = None, [text]
    for ncol in range(max(20, int(w_mm / (0.50 * size * 25.4 / 72.0))), 19, -2):
        lines = textwrap.wrap(text, ncol)
        if t is not None:
            t.remove()
        t = fig.text(x_mm / (FIG_W * 25.4), y_mm / h_mm, "\n".join(lines), ha="left", va="top",
                     fontsize=size, color=color, linespacing=linespacing)
        fig.canvas.draw()
        if t.get_window_extent(renderer=r).width / fig.dpi * 25.4 <= w_mm + 0.5:
            break
    return t, len(lines) * size * linespacing * 25.4 / 72.0


def pack_rows(fig, bands, top_mm, gap_mm=2.2, bottom_mm=0.6, name=""):
    """Pack a multi-row figure vertically from measured tight bounding boxes.

    `bands` is a top-to-bottom list of items:
      ("row", [ax, ...])                      - axes that move together (ticks/labels/titles included)
      ("note", "text", dict(x_mm=.., w_mm=.., size=..))  - a figure-level note line
    Axes are drawn first at provisional positions; this function then measures what they actually
    occupy (tight bbox, so descending tick labels and titles count) and re-places the whole stack
    from `top_mm` downwards with `gap_mm` between items. Hand-picked y values are how the first
    draft ended up with notes printed across the tick labels of the panel above them.
    Returns {band index: top edge in mm}.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    h_mm = fig.get_figheight() * 25.4
    items = []
    for b in bands:
        if b[0] == "row":
            boxes = [ax.get_tightbbox(r) for ax in b[1]]
            y1 = max(bb.y1 for bb in boxes) / fig.dpi * 25.4
            y0 = min(bb.y0 for bb in boxes) / fig.dpi * 25.4
            items.append(dict(kind="row", ref=b[1], top=y1, h=y1 - y0))
        else:
            kw = dict(b[3]) if len(b) > 3 else {}
            x_mm = kw.pop("x_mm", 10.0)
            kw.pop("y_mm", None)
            t, h = note(fig, x_mm, 0.0, kw.pop("w_mm", 158.0), b[1], **kw)
            items.append(dict(kind="note", ref=t, x=x_mm, top=0.0, h=h))
    need = sum(it["h"] for it in items) + gap_mm * (len(items) - 1)
    avail = top_mm - bottom_mm
    # Too tall for the page: shorten the gaps first, then shrink the row heights (about their own
    # centre, keeping the width) until the stack fits. Text keeps its point size, so a row that is
    # squashed too far will show up in the overlap report rather than silently off the page.
    rounds = 0
    while need > avail and rounds < 5:
        rounds += 1
        rows_h = sum(it["h"] for it in items if it["kind"] == "row")
        notes_h = sum(it["h"] for it in items if it["kind"] == "note")
        n_gaps = max(1, len(items) - 1)
        gap_mm = max(1.2, (avail - rows_h - notes_h) / n_gaps)
        need = sum(it["h"] for it in items) + gap_mm * n_gaps
        if need <= avail or rows_h <= 1:
            break
        f = max(0.55, (avail - notes_h - gap_mm * n_gaps) / rows_h)
        for it in items:
            if it["kind"] != "row":
                continue
            for ax in it["ref"]:
                x0, y0, w, h = ax.get_position().bounds
                ax.set_position([x0, y0 + h * (1 - f) / 2.0, w, h * f])
        fig.canvas.draw()
        for it in items:
            if it["kind"] == "row":
                boxes = [ax.get_tightbbox(r) for ax in it["ref"]]
                y1 = max(bb.y1 for bb in boxes) / fig.dpi * 25.4
                y0 = min(bb.y0 for bb in boxes) / fig.dpi * 25.4
                it["top"], it["h"] = y1, y1 - y0
        need = sum(it["h"] for it in items) + gap_mm * n_gaps
    if need > avail + 0.05:
        print("WARN pack_rows: content still needs %.1f mm of %.1f mm after %d shrink rounds"
              % (need, avail, rounds))
    tops, cur = [], top_mm
    for it in items:
        delta = cur - it["top"]
        if it["kind"] == "row":
            for ax in it["ref"]:
                x0, y0, w, h = ax.get_position().bounds
                ax.set_position([x0, y0 + delta / h_mm, w, h])
        else:
            it["ref"].set_position((it["ref"].get_position()[0], cur / h_mm))
        tops.append(cur)
        cur -= it["h"] + gap_mm
    if name:
        print("%s: packed %d bands, %.1f mm used, bottom edge %.1f mm"
              % (name, len(items), top_mm - cur + gap_mm, cur + gap_mm))
    return tops


def _ticks(ax):
    """(axis_name, label_artist, loc, limits) for every major tick that has a label.

    Do NOT pair ax.get_xticks() with ax.get_xticklabels(): matplotlib drops the label artists of ticks
    it decides not to show, so the two sequences have different lengths and zip() silently pairs the
    wrong numbers (that bug made the first version of this check report phantom ticks that were fine).
    """
    out = []
    if not ax.axison:
        return out          # an axes switched off draws no ticks at all (its locator still has them)
    for name, axis, lim in (("x", ax.xaxis, ax.get_xlim()), ("y", ax.yaxis, ax.get_ylim())):
        for tick in axis.get_major_ticks():
            try:
                loc = tick.get_loc()
            except Exception:
                continue
            out.append((name, tick.label1, loc, lim))
    return out


def tidy_ticks(fig):
    """Remove ticks that lie outside their axes' view interval.

    Matplotlib 3.10 draws the label of a tick outside the limits (the default locator returns 1.0 for
    a 0-0.95 axis): the first Fig 2 draft carried a stray "0.8" seven millimetres above panel c, where
    it collided with the figure title, and Fig 5 had a "20" on a 0-16 axis. Merely hiding the label is
    not enough - the next draw brings it back - so the ticks are pinned with a FixedLocator, which
    keeps the axis' own formatter (date axes included). Call this right before the checks."""
    from matplotlib.ticker import FixedLocator
    dropped = 0
    for ax in fig.axes:
        if not ax.axison:
            continue
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            locs = [float(t) for t in axis.get_majorticklocs()]
            keep = [t for t in locs if lo <= t <= hi]
            if len(keep) != len(locs):
                axis.set_major_locator(FixedLocator(keep))
                dropped += len(locs) - len(keep)
    if dropped:
        print("tidy_ticks: dropped %d tick(s) outside their axes" % dropped)
    return dropped


def check_ticks(fig, name=""):
    """Report tick labels drawn outside their axes' data limits, and any text off the page."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    page = fig.get_window_extent(r)
    bad = []
    for k, ax in enumerate(fig.axes):
        for _name, lab, loc, lim in _ticks(ax):
            if not lab.get_text().strip() or not lab.get_visible():
                continue
            lo, hi = min(lim), max(lim)
            span = hi - lo
            if loc < lo - 0.02 * span or loc > hi + 0.02 * span:
                bad.append(("phantom tick %s" % lab.get_text(), "axes %d lim %.3f..%.3f" % (k, lo, hi)))
            bb = lab.get_window_extent(renderer=r)
            if bb.x0 < page.x0 - 1 or bb.x1 > page.x1 + 1 or bb.y0 < page.y0 - 1 or bb.y1 > page.y1 + 1:
                bad.append(("off-page tick %s" % lab.get_text(), "axes %d" % k))
        for t in list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if t is None or not t.get_text().strip():
                continue
            bb = t.get_window_extent(renderer=r)
            if bb.x0 < page.x0 - 1 or bb.x1 > page.x1 + 1 or bb.y0 < page.y0 - 1 or bb.y1 > page.y1 + 1:
                bad.append(("off-page text %s" % t.get_text()[:22], "axes %d" % k))
    print("tick check %s: %s" % (name, "PASS" if not bad else "FAIL (%d)" % len(bad)))
    for b in bad[:10]:
        print("    ", b)
    return not bad


def fit_ylim(ax, pad=0.25):
    """Extend the lower ylim bound so that it holds every text/patch (keeps content from being clipped by
    the axes - the mistake schematic panels make most often)."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    lo, hi = ax.get_ylim()
    lows = [lo]
    for t in ax.texts:
        if t.get_text().strip():
            lows.append(t.get_window_extent(renderer=rend).transformed(inv).y0)
    for p in ax.patches:
        lows.append(p.get_window_extent(rend).transformed(inv).y0 if hasattr(p, "get_window_extent") else lo)
    ax.set_ylim(min(lows) - pad, hi)
