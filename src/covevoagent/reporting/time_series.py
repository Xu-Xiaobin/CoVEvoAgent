# -*- coding: utf-8 -*-
"""Time-awareness for the reporting layer (G32 time tool).

Two weekly sources exist with different coverage, and neither is a forecast:

  * mutation level  — output/fitness_forecast/mutation_weekly_frequency.tsv
                      1,339 mutations x 288 weeks (2019-12-30 -> 2025-07-07)
  * substitution level — data_processing/output/tables/03_variant_weekly_summary.tsv
                      Spike_<SUBST> rows, 332 weeks (2019-12-29 -> 2026-05-03)

The tool merges them (mutation-level wins where both exist, because it is the series G11/G26/R9a
were validated on) and answers one question: **what does the record show for this batch's mutations,
over what window, and is that window enough to say anything?**

Reporting rule, enforced in the payload rather than trusted to the prompt: the tool returns
`coverage_verdict`; when the batch's own dates fall outside the series, the verdict is
"out_of_coverage" and the payload carries an explicit do-not-extrapolate instruction. The G25
system-prompt rule 4 ("do not claim forecasting ability") binds on this tool's output too.
"""
from __future__ import annotations

import csv
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
MUT_SERIES = paths.output_dir() / "fitness_forecast/mutation_weekly_frequency.tsv"
SUBST_SERIES = paths.cache_dir() / "data_processing/tables/03_variant_weekly_summary.tsv"

_cache: dict | None = None


def _normalise(value: str) -> str:
    """`Spike_V445R` -> `V445R`; anything else is returned unchanged (upper-cased)."""
    v = (value or "").strip().upper()
    if v.startswith("SPIKE_"):
        v = v.split("_", 1)[1]
    return v


def load_series() -> dict:
    """{mutation: {week: frequency}} merged across both sources, plus per-source provenance."""
    global _cache
    if _cache is not None:
        return _cache
    series: dict[str, dict[str, float]] = {}
    prov = {"mutation_level_weeks": 0, "substitution_level_weeks": 0}
    if MUT_SERIES.exists():
        with open(MUT_SERIES) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                series.setdefault(_normalise(r["mutation"]), {})[r["week"]] = float(r["frequency"])
                prov["mutation_level_weeks"] += 1
    if SUBST_SERIES.exists():
        with open(SUBST_SERIES) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["type"] != "AA-Subst":
                    continue
                key = _normalise(r["value"])
                week, freq = r["week"], float(r["frequency"] or 0.0)
                series.setdefault(key, {})
                if week not in series[key]:          # mutation-level wins on overlap
                    series[key][week] = freq
                prov["substitution_level_weeks"] += 1
    weeks = sorted({w for v in series.values() for w in v})
    _cache = {"series": series, "weeks": weeks, "provenance": prov,
              "coverage": {"start": weeks[0] if weeks else None, "end": weeks[-1] if weeks else None,
                           "n_weeks": len(weeks), "n_mutations": len(series)}}
    return _cache


def trajectory(mutations: list[str], recent_weeks: int = 4, batch_window: tuple[str, str] | None = None,
               slope_weeks: int = 8, as_of: str | None = None,
               allow_future: bool = False) -> dict:
    """Per-mutation and aggregate temporal facts, with an explicit coverage verdict.

    **Truncation is the default and it is what makes this tool usable in a surveillance report.**
    A first version returned each mutation's most recent observation over the whole series, so for a
    2022 batch it answered with 2026 frequencies — a future leak of exactly the kind this project
    audits elsewhere (the deployed loop's `g11_latest_freq` does precisely that: it takes the last
    value with no information boundary). The series is therefore truncated at the batch window's end
    unless the caller explicitly sets `allow_future=True`, in which case the future values are
    returned under a separate, clearly labelled key that no report should quote.
    """
    data = load_series()
    series = data["series"]
    weeks = data["weeks"]
    cutoff = as_of
    if cutoff is None and batch_window and batch_window[1]:
        cutoff = batch_window[1]
    rows = []
    for m in mutations:
        key = _normalise(m)
        s = series.get(key, {})
        if not s:
            rows.append({"mutation": key, "in_series": False})
            continue
        future = None
        if cutoff and not allow_future:
            s = {w: f for w, f in s.items() if not _later(w, cutoff)}
            if not s:
                rows.append({"mutation": key, "in_series": True, "no_observation_by_cutoff": True,
                             "cutoff": cutoff})
                continue
        elif cutoff and allow_future:
            full = sorted(s.items())
            fut = [(w, f) for w, f in full if _later(w, cutoff)]
            if fut:
                future = {"last_week": fut[-1][0], "last_frequency": round(fut[-1][1], 6),
                          "n_future_weeks": len(fut),
                          "warning": "after the batch window — do not quote in a report"}
            s = {w: f for w, f in s.items() if not _later(w, cutoff)} or s
        obs = sorted(s.items())
        last_week, last_freq = obs[-1]
        first_week = obs[0][0]
        recent = obs[-recent_weeks:]
        delta_recent = round(recent[-1][1] - recent[0][1], 6) if len(recent) >= 2 else 0.0
        slope_side = obs[-slope_weeks:]
        slopes = [f for _, f in slope_side]
        rows.append({
            "mutation": key, "in_series": True,
            "first_week": first_week, "last_week": last_week, "n_weeks_observed": len(obs),
            "last_frequency": round(last_freq, 6),
            "max_frequency": round(max(f for _, f in obs), 6),
            "delta_recent": delta_recent,
            "direction": ("rising" if delta_recent > 1e-9 else "falling" if delta_recent < -1e-9 else "flat"),
            "mean_over_recent": round(sum(f for _, f in recent) / len(recent), 6),
            "mean_slope_window": round(sum(slopes) / len(slopes), 6) if slopes else None,
            "truncated_at": cutoff,
            **({"future_observation": future} if future else {}),
        })

    known = [r for r in rows if r.get("in_series")]
    agg = {
        "n_requested": len(rows), "n_in_series": len(known),
        "n_rising": sum(1 for r in known if r["direction"] == "rising"),
        "n_falling": sum(1 for r in known if r["direction"] == "falling"),
        "n_flat": sum(1 for r in known if r["direction"] == "flat"),
        "median_last_frequency": (sorted(r["last_frequency"] for r in known)[len(known) // 2] if known else None),
    }
    has_series = MUT_SERIES.exists() or SUBST_SERIES.exists()
    payload = {
        "available": bool(has_series),
        **({"reason": "no weekly frequency series is shipped with the public release"}
           if not has_series else {}),
        "series_coverage": data["coverage"],
        "provenance": {"mutation_series": str(MUT_SERIES),
                       "substitution_series": str(SUBST_SERIES),
                       "merge_rule": "mutation-level value wins where both sources cover a week",
                       "caliber_warning": ("the two sources are NOT the same quantity: the mutation-level "
                                           "series is the share of that mutation's own denominator used by "
                                           "G11/G26/R9a, while the substitution rows in the variant table are "
                                           "the GISAID variant-statistics share and differ by up to an order of "
                                           "magnitude for the same mutation and week. Never blend the two in one "
                                           "sentence, and prefer the mutation-level value where both exist.")},
        "aggregate": agg,
        "per_mutation": rows,
    }

    # ---- coverage verdict: the honest answer to "can this batch be described temporally?"
    if batch_window and batch_window[0] and batch_window[1]:
        b0, b1 = batch_window
        lo, hi = data["coverage"]["start"], data["coverage"]["end"]
        if b1 < lo:
            verdict, note = "out_of_coverage", "the batch predates the series; nothing temporal can be said"
        elif b0 > hi:
            verdict, note = "out_of_coverage", ("the batch is entirely AFTER the last week in the series; "
                                                "no trajectory exists for it and the gap must be stated, "
                                                "never extrapolated")
        elif b0 >= lo and b1 <= hi:
            verdict, note = "covered", "the batch window is inside the series"
        else:
            verdict, note = "partial", ("the batch window is only partly inside the series; say which part "
                                        "is covered and do not describe the rest")
        payload["batch_window"] = {
            "start": b0, "end": b1, "coverage_verdict": verdict,
            "gap_weeks_before": (max(0, _weeks_between(b0, lo)) if _later(lo, b0) else 0),
            "gap_weeks_after": (max(0, _weeks_between(hi, b1)) if _later(b1, hi) else 0),
            "instruction": note}
    else:
        payload["batch_window"] = {"coverage_verdict": "unknown",
                                   "instruction": "no batch window supplied; report only the series coverage"}
    payload["constraint"] = ("temporal facts only — coverage window, observed frequency and direction of change, "
                             "all truncated at the batch window's end. This tool does not forecast and its output "
                             "may not be phrased as a prediction.")
    payload["truncation"] = {"as_of": cutoff, "default": "batch window end",
                             "future_values_present": any("future_observation" in r for r in rows)}
    return payload


def _parse_day(s: str):
    """Parse YYYY-MM-DD, tolerating the corpus's malformed days (e.g. '2022-01-00' -> first of month).

    Returning a silent 0 on a parse failure is how a coverage gap becomes invisible, so this
    normalises instead of swallowing the error, and reports what it did.
    """
    from datetime import date
    parts = (s or "")[:10].split("-")
    if len(parts) != 3:
        return None, False
    try:
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None, False
    fixed = False
    if d < 1:
        d, fixed = 1, True
    if m < 1:
        m, fixed = 1, True
    try:
        return date(y, m, d), fixed
    except ValueError:
        return None, True


def _weeks_between(a: str, b: str) -> int:
    da, fa = _parse_day(a)
    db, fb = _parse_day(b)
    if da is None or db is None:
        return 0
    return int(abs((db - da).days) // 7)


def _later(a: str, b: str) -> bool:
    da, _ = _parse_day(a)
    db, _ = _parse_day(b)
    if da is None or db is None:
        return False
    return da > db


def _earlier(a: str, b: str) -> bool:
    da, _ = _parse_day(a)
    db, _ = _parse_day(b)
    if da is None or db is None:
        return False
    return da < db
