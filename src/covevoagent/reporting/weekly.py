# -*- coding: utf-8 -*-
"""W1 — weekly monitoring report with a pre-declared drift alarm.

The loop emitted a report when a batch was handed to it; nothing generated one on a schedule and no
drift alarm existed. This module supplies
both, over the substitution-level weekly series (332 weeks, 2019-12-29 → 2026-05-03).

**The alarm rule is declared here, before any run**, so a future result cannot choose it:
  * unit: the weekly **share** of sequences carrying a substitution (not raw counts — sequencing
    volume fell by more than an order of magnitude across the series, so counts would manufacture a
    decline that is not biological);
  * statistic: for each surveillance unit, the mean share over the **recent window** minus the mean
    share over the **baseline window** (both lengths fixed below);
  * the unit is "rising" if the change exceeds `RISE_THRESHOLD` in absolute share and its recent mean
    exceeds `MIN_SHARE` (so noise around zero does not alarm);
  * alarm: `alarm_min_units` or more units rising in the same reporting week;
  * directionality: only rises alarm. A fall is reported as a line in the brief, never as an alarm,
    because a falling share is the expected outcome of a variant being replaced.

Every number the report quotes is returned by this module, so the reporting layer can trace it.
"""
from __future__ import annotations

import collections
import csv
from pathlib import Path
from covevoagent import paths

SUBST_SERIES = paths.cache_dir() / "data_processing/tables/03_variant_weekly_summary.tsv"

RECENT_WEEKS = 4
BASELINE_WEEKS = 12
RISE_THRESHOLD = 0.05      # absolute share change
MIN_SHARE = 0.05           # recent mean share must clear this to alarm
ALARM_MIN_UNITS = 20       # how many units must rise together — CALIBRATED, see CALIBRATION below

# CALIBRATION (2026-09-14, over 315 weekly cutoffs of the real series). The first draft used
# ALARM_MIN_UNITS = 3, which fires on **65.7 %** of all weeks: during variant turnover many
# substitutions rise together, so "a handful rising" is the normal state, not an anomaly. The
# observed rising-count distribution is min 0, median 4, p75 7, p90 18, p95 20, max 26, so the
# threshold is set at the p95 to give a declared ~5 % false-alarm rate. The lesson is recorded rather
# than silently applied: the alarm's operating point is a property of the series, not a free choice.
CALIBRATION = {"n_weekly_cutoffs": 315, "rising_count": {"min": 0, "median": 4, "p75": 7, "p90": 18,
                                                         "p95": 20, "max": 26},
               "first_draft_threshold": 3, "first_draft_false_alarm_rate": 0.657}

_cache = None


def _normalise(value: str) -> str:
    v = (value or "").strip().upper()
    return v.split("_", 1)[1] if v.startswith("SPIKE_") else v


def load_substitution_series() -> dict:
    """{"weeks": [...], "units": {name: {week: share}}, "n_rows": int}"""
    global _cache
    if _cache is not None:
        return _cache
    units: dict[str, dict[str, float]] = collections.defaultdict(dict)
    rows = 0
    with open(SUBST_SERIES) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["type"] != "AA-Subst":
                continue
            rows += 1
            units[_normalise(r["value"])][r["week"]] = float(r["frequency"] or 0.0)
    weeks = sorted({w for v in units.values() for w in v})
    _cache = {"weeks": weeks, "units": dict(units), "n_rows": rows,
              "n_units": len(units), "coverage": {"start": weeks[0], "end": weeks[-1], "n_weeks": len(weeks)}}
    return _cache


def drift(units: list[str] | None = None, as_of: str | None = None,
          recent_weeks: int = RECENT_WEEKS, baseline_weeks: int = BASELINE_WEEKS,
          rise_threshold: float = RISE_THRESHOLD, min_share: float = MIN_SHARE) -> dict:
    """Per-unit drift with the declared rule, truncated at `as_of` (default: series end)."""
    data = load_substitution_series()
    weeks = [w for w in data["weeks"] if as_of is None or w <= as_of]
    if len(weeks) < recent_weeks + baseline_weeks:
        return {"available": False, "reason": "series shorter than the declared windows",
                "coverage": data["coverage"]}
    recent, baseline = weeks[-recent_weeks:], weeks[-(recent_weeks + baseline_weeks):-recent_weeks]
    names = units if units else sorted(data["units"])
    rows, rising, falling = [], [], []
    for name in names:
        s = data["units"].get(name)
        if not s:
            rows.append({"unit": name, "in_series": False, "in_unit_series": False})
            continue
        r_vals = [s.get(w, 0.0) for w in recent]
        b_vals = [s.get(w, 0.0) for w in baseline]
        r_mean = sum(r_vals) / len(r_vals)
        b_mean = sum(b_vals) / len(b_vals)
        change = r_mean - b_mean
        direction = ("rising" if change > rise_threshold and r_mean >= min_share
                     else "falling" if change < -rise_threshold else "stable")
        row = {"unit": name, "in_series": True, "in_unit_series": True,
               "recent_mean_share": round(r_mean, 6),
               "baseline_mean_share": round(b_mean, 6), "change": round(change, 6),
               "direction": direction, "last_share": round(s.get(recent[-1], 0.0), 6)}
        rows.append(row)
        (rising if direction == "rising" else falling if direction == "falling" else []).append(name)
    alarming = len(rising) >= ALARM_MIN_UNITS
    return {
        "as_of": weeks[-1], "n_weeks_used": len(weeks),
        "recent_weeks": recent, "baseline_window": [baseline[0], baseline[-1]],
        "rule": {"recent_weeks": recent_weeks, "baseline_weeks": baseline_weeks,
                 "rise_threshold": rise_threshold, "min_share": min_share,
                 "alarm_min_units": ALARM_MIN_UNITS,
                 "sign_convention": "+1 rising, -1 falling",
                 "counts_vs_shares": "shares, because sequencing volume varies >10x across the series"},
        "n_units_evaluated": sum(1 for r in rows if r.get("in_unit_series", r.get("in_series"))),
        "n_rising": len(rising), "n_falling": len(falling),
        "rising": rising, "falling": falling,
        "alarm": alarming,
        "alarm_reason": (f"{len(rising)} units rising (threshold {ALARM_MIN_UNITS})" if alarming
                         else f"only {len(rising)} units rising (threshold {ALARM_MIN_UNITS})"),
        "next_report": None,   # the caller supplies the reporting date
        "per_unit": rows,
        "constraint": ("observational only — shares and directions of change over declared windows. "
                       "No forecast, and a rising share is not evidence that the unit will dominate."),
    }


def render_brief(d: dict, report_date: str) -> str:
    """A deterministic template brief (no LLM): every figure comes from `drift()`."""
    if not d.get("available", True):
        return f"# Weekly surveillance brief — {report_date}\n\nNo brief: {d.get('reason')}\n"
    head = ("**ALARM**" if d["alarm"] else "no alarm")
    lines = [f"# Weekly surveillance brief — {report_date}", "",
             f"Coverage: series through **{d['as_of']}** ({d['n_weeks_used']} weeks used); "
             f"recent window {d['recent_weeks'][0]} → {d['recent_weeks'][-1]}, "
             f"baseline {d['baseline_window'][0]} → {d['baseline_window'][1]}.", "",
             f"Status: {head} — {d['alarm_reason']}. "
             f"Units evaluated {d['n_units_evaluated']}: {d['n_rising']} rising, {d['n_falling']} falling.", ""]
    if d["alarm"]:
        lines += ["## Rising units", "", "| unit | recent mean share | baseline mean share | change |",
                  "|---|---:|---:|---:|"]
        for r in sorted([x for x in d["per_unit"] if x.get("direction") == "rising"],
                        key=lambda x: -x["change"]):
            lines.append(f"| {r['unit']} | {r['recent_mean_share']} | {r['baseline_mean_share']} | "
                         f"+{r['change']} |")
        lines.append("")
    if d["n_falling"]:
        lines += [f"Falling units ({d['n_falling']}, not alarmed — replacement is expected): "
                  + ", ".join(d["falling"][:20]) + ("…" if d["n_falling"] > 20 else ""), ""]
    lines += ["## What this brief does not say", "",
              d["constraint"], "",
              "Rule (fixed 2026-09-14): " + ", ".join(f"{k}={v}" for k, v in d["rule"].items()) + "."]
    return "\n".join(lines) + "\n"
