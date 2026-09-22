#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G37 ①+② — a scheduler that exists, and a trigger that is only allowed to measure.

**Why this file exists.** The §33 audit found the loop's measurement chain fully automated inside a
batch but nothing that starts one: no cron, no systemd unit, no watchdog anywhere in the repository,
and `agent/weekly_monitor/run_weekly.py` a CLI entry point that nothing invoked. The audit's verdict
was that closing this needs "a scheduler plus a trigger, not research" — this is both, with the
constraint the audit also named: **the trigger may start a measurement and may never issue a
forecast.**

**Scheduling model.** No daemon, because the deployment has no cron/service manager this process may
install into. Instead every invocation is a *tick*: read `state.json`, decide what is due since the
last tick, do the cheap work, write the state back. Ticks are therefore idempotent and safe to run
from cron, a systemd timer, or `--serve` (a sleep loop), and `--now` makes a tick reproducible for
tests. The installed schedule is one line the operator owns:

    # every 6 hours — the tick does nothing when nothing is due
    0 */6 * * * cd "$COVEVOAGENT_ROOT" && python -m covevoagent.scheduler.schedule tick >> /tmp/covevoagent_scheduler.log 2>&1

**Two jobs.**
  * `weekly_brief` — the L2 cadence: render the dated brief from `agentkit/weekly.py`, truncated at
    the series' own last week. Cheap, local, runs unattended.
  * `alarm_calibration` — the sensitivity/specificity test. Quarterly, not weekly: it is a
    calibration of the detector, and running the injection test on every tick would be both wasteful
    and a way to "re-verify" the same operating point repeatedly.
  * `trigger_batch` — the wired trigger (item ②). It evaluates the **same** `weekly.drift()` the brief
    reports, and when the declared alarm fires on a *new* observation it writes a prepared,
    ready-to-submit G16 batch command plus an audit record. It does **not** score anything: GPU work
    on this project is submitted by the user to ACP, and the trigger's job is to make that submission
    one copy-paste instead of a decision.

**The no-forecast rule binds the trigger.** A drift alarm is a statement about the observed series
(units whose *measured* share rose between two declared windows). The trigger carries that wording
verbatim into the job record and refuses to phrase the alarm as a prediction; `verify_scheduler.py`
checks that every queued job carries the constraint, so the rule cannot be dropped by a later edit
without a test failing.

Usage
  python agent/scheduler/schedule.py tick [--now ISO8601] [--dry-run] [--force JOB] [--allow-future]
  python agent/scheduler/schedule.py status
  python agent/scheduler/schedule.py serve [--interval-minutes 360]
  python agent/scheduler/schedule.py cron-line
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from covevoagent import paths

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

from covevoagent.reporting import weekly  # noqa: E402

STATE = HERE / "state.json"
QUEUE = HERE / "queue.jsonl"
REGISTRY = HERE / "registry.json"
WEEKLY_OUT = paths.output_dir() / "prospective/weekly_monitor/output/weekly"
ACCOUNT = "esm_ft/esm_rbd_dapt/output/surveillance_loop"

# --- declared cadences and trigger parameters (frozen here, before any tick) ---
DEFAULT_REGISTRY = {
    "registry_version": 1,
    "declared": "2026-09-16",
    "jobs": [
        {"job": "weekly_brief", "every": "7d", "kind": "local",
         "what": "render the dated L2 brief from the substitution-level series"},
        {"job": "alarm_calibration", "every": "90d", "kind": "local",
         "what": "sensitivity/specificity of the drift alarm on injected drift"},
        {"job": "trigger_batch", "every": "1d", "kind": "prepare_then_submit",
         "what": ("when the declared drift alarm fires on a new observation, prepare a G16 batch "
                  "run for the affected window")},
    ],
    "trigger": {
        "lookback_weeks": 12,
        "freshness_max_gap_weeks": 8,
        "min_window_sequences": 500,
        "batch_sources": {
            "slicer": {
                "what": "slice an existing export through scripts/g16_make_batch_slice.py",
                "reads": "esm_ft/data_processing/output/tables/01_clean_metadata.tsv",
                "use_when": ("no newer export has landed; fast, but the batch cannot be newer than the "
                             "dump, and the frontier month may hold very few records"),
                "measured_2026_09_16": {
                    "table_rows": 17587578,
                    "last_month": "2026-04", "last_month_records": 762,
                    "dense_through": "2025-12",
                    "reading": ("the frontier month is thin (762 records) while 2025-10..2025-11 hold "
                                "17,378 and 10,434, so 'the table reaches 2026-04' is not the same "
                                "claim as 'a 2026-04 batch is worth scoring' — hence the density gate. "
                                "This block is the declared expectation; the live values come from "
                                "`slicer_frontier()` at trigger time and are written into each job's "
                                "batch.data_freshness (2026-09-16 run: dense_through = 2026-01, which "
                                "is later than this note assumed — the code measures, the note "
                                "anticipates, and the measurement wins"),
                },
            },
            "prepared_export": {
                "what": ("a GISAID export the operator has placed on disk, translated/aligned by "
                         "Nextclade and passed to the loop as FASTA + metadata"),
                "reaches_collection_dates_through": "the export's own last date",
                "use_when": "genuinely new sequences exist; this is the only path that moves the frontier",
            },
        },
        "default_source": "slicer",
        "submission": "ACP — the user submits the printed command (project standing division of labour)",
        "no_forecast": True,
        "constraint": (
            "measurement only: the alarm states that the MEASURED share of these units rose between "
            "the declared recent and baseline windows. It is not a forecast, it does not say any unit "
            "will dominate, and the batch it triggers only scores sequences that already exist."),
    },
}


def _rel(path) -> str:
    """Repo-relative when possible; absolute otherwise (a redirected output dir is legitimate)."""
    p = path if Path(path).is_absolute() else HERE / path
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_iso(text: str) -> datetime:
    t = text.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(t)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text())
    return default


def save_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False))


def load_registry() -> dict:
    return load_json(REGISTRY, DEFAULT_REGISTRY)


def period_seconds(every: str) -> int:
    unit = every[-1]
    n = int(every[:-1])
    return n * {"d": 86400, "h": 3600, "m": 60}[unit]


# ------------------------------------------------------------------ job 1: the weekly brief
def job_weekly_brief(state: dict, now: datetime, dry_run: bool, **kw) -> dict:
    drift = weekly.drift(as_of=None if kw.get("allow_future") else state.get("series_as_of"))
    report_date = drift.get("as_of") if drift.get("available", True) else now.date().isoformat()
    outdir = Path(WEEKLY_OUT)          # module attribute, so tests can redirect it
    path = outdir / f"weekly_brief_{report_date}.md"
    brief = weekly.render_brief(drift, str(report_date))
    if not dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        path.write_text(brief, encoding="utf-8")
        # keep the machine-readable twin the reporting layer reads
        run = load_json(outdir / "weekly_run.json", {})
        run["brief"] = {"report_date": str(report_date), "as_of": drift.get("as_of"),
                        "alarm": drift.get("alarm"), "n_rising": drift.get("n_rising"),
                        "n_falling": drift.get("n_falling"),
                        "n_units_evaluated": drift.get("n_units_evaluated"),
                        "rising": drift.get("rising", [])[:20], "rule": drift.get("rule"),
                        "scheduled_tick": now.isoformat()}
        run.setdefault("provenance", {})["brief_written_by"] = "agent/scheduler/schedule.py"
        save_json(outdir / "weekly_run.json", run)
    return {"job": "weekly_brief", "status": "ok" if not dry_run else "dry-run",
            "report_date": str(report_date), "as_of": drift.get("as_of"),
            "alarm": drift.get("alarm"), "n_rising": drift.get("n_rising"),
            "artifact": _rel(path),
            "note": "observation over the series' own last week; no forecast beyond it"}


# ------------------------------------------------------- job 2: alarm calibration (quarterly)
def job_alarm_calibration(state: dict, now: datetime, dry_run: bool, **kw) -> dict:
    import run_weekly  # noqa: E402  (kept as a module; its CLI stays the manual path)
    test = run_weekly.alarm_test(kw.get("control_as_of") or "2024-06-30")
    ok = bool(test.get("checks", {}).get("fires_on_large_injected_drift")) and \
        bool(test.get("checks", {}).get("silent_on_control"))
    if not dry_run:
        save_json(HERE / "alarm_calibration.json", {"ran_at": now.isoformat(), **test})
    return {"job": "alarm_calibration", "status": "ok" if ok else "FAIL",
            "verdict": test.get("verdict"),
            "artifact": "agent/scheduler/alarm_calibration.json"}


# ------------------------------------------------------------- job 3: the wired trigger (item ②)
def slicer_frontier() -> dict:
    """What the slicer can actually reach: the last collection month **and how many records are in
    it**, from the table it reads (measured, not trusted from a docstring).

    A frontier month with a handful of records is not a frontier: it would produce a batch of noise
    while looking current. Both numbers are therefore returned and both gate the trigger.
    """
    meta = paths.cache_dir() / "data_processing/tables/01_clean_metadata.tsv"
    out = {"table": str(meta.relative_to(REPO)) if meta.exists() else None,
           "last_month": None, "last_month_records": 0, "dense_through": None, "per_month": {}}
    if not meta.exists():
        return out
    import csv as _csv
    months: dict[str, int] = {}
    with open(meta) as fh:
        r = _csv.DictReader(fh, delimiter="\t")
        col = "sample_collection_date" if "sample_collection_date" in (r.fieldnames or []) else None
        if col is None:
            return out
        for row in r:
            d = (row.get(col) or "")[:7]
            if len(d) == 7:
                months[d] = months.get(d, 0) + 1
    if not months:
        return out
    out["per_month"] = months          # full histogram; the display tail is derived below
    out["per_month_tail"] = dict(sorted(months.items())[-6:])
    out["last_month"] = max(months)
    out["last_month_records"] = months[out["last_month"]]
    # "dense through" = the last month, walking back, that still holds at least half the median
    # volume of the trailing year: a tail of thin months does not make a usable window.
    recent = [months[m] for m in sorted(months)[-12:]]
    median = sorted(recent)[len(recent) // 2]
    dense = out["last_month"]
    for m in sorted(months, reverse=True):
        if months[m] >= max(1, median // 2):
            dense = m
            break
    out["dense_through"] = dense
    out["median_recent_month_records"] = median
    return out


def _window(as_of: str, lookback_weeks: int) -> tuple[str, str]:
    """Batch window = the months covered by the observation's lookback. No lag constant: the window
    ends at the observation month, and whether that month is worth scoring is the freshness gate's
    question, not something a hidden offset should paper over."""
    end = as_of[:7]
    return _start_month(end, lookback_weeks), end


def _month_range(start_month: str, end_month: str) -> list[str]:
    y, m = (int(x) for x in start_month.split("-"))
    ye, me = (int(x) for x in end_month.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


def _start_month(end_month: str, lookback_weeks: int) -> str:
    y, m = (int(x) for x in end_month.split("-"))
    back = max(1, round(lookback_weeks / 4.345))
    m -= back
    while m < 1:
        m += 12
        y -= 1
    return f"{y:04d}-{m:02d}"


def job_trigger_batch(state: dict, now: datetime, dry_run: bool, **kw) -> dict:
    reg = load_registry()
    trig = reg["trigger"]
    drift = weekly.drift(as_of=state.get("series_as_of"))
    if not drift.get("available", True):
        return {"job": "trigger_batch", "status": "skip", "why": drift.get("reason")}
    as_of = drift["as_of"]
    fired = bool(drift.get("alarm"))
    already = state.get("last_trigger_as_of")
    if not fired:
        return {"job": "trigger_batch", "status": "no_alarm", "as_of": as_of,
                "n_rising": drift.get("n_rising"), "alarm_reason": drift.get("alarm_reason"),
                "note": "nothing queued — the alarm is the only entry point to a batch run"}
    if already == as_of:
        # Hysteresis is a guard, not a cadence: --force may ignore the timer but must NOT be able to
        # queue a second batch for an observation that has already produced one. (It could: the first
        # version consulted kw["force"] here and the test caught the duplicate on the second tick.)
        return {"job": "trigger_batch", "status": "already_acted", "as_of": as_of,
                "last_trigger_as_of": already,
                "note": ("the same observation has already produced a job; hysteresis, not a re-run. "
                         "Re-arming requires a new observation date or --reset.")}

    start_month, end_month = _window(as_of, int(trig["lookback_weeks"]))
    batch_name = f"sched_{start_month.replace('-', '')}_{end_month.replace('-', '')}"
    outdir = f"{ACCOUNT}/{batch_name}"
    source = kw.get("source") or trig.get("default_source", "slicer")
    frontier = slicer_frontier() if source == "slicer" else None
    stale_weeks, window_records, dense_enough = None, None, True
    if source == "slicer" and frontier and frontier.get("last_month"):
        fm = frontier["last_month"]
        stale_weeks = max(0, round(
            (datetime.fromisoformat(end_month + "-01") - datetime.fromisoformat(fm + "-01")).days / 7))
        window_records = sum(frontier["per_month"].get(m, 0)
                             for m in _month_range(start_month, end_month))
        dense_enough = window_records >= int(trig["min_window_sequences"])
    fresh_enough = ((stale_weeks is None or stale_weeks <= int(trig["freshness_max_gap_weeks"]))
                    and dense_enough)
    if source == "slicer":
        command = (
            f"cd {REPO}/esm_ft/esm_rbd_dapt && "
            f"SLICE_START={start_month} SLICE_END={end_month} AS_OF={as_of} ESCAPE_CHANNEL=v3 "
            f"bash bash/g16_surveillance_acp.sh \"\" \"\" {batch_name}"
        )
        data_path_note = (f"slice of the existing export; that dump reaches collection dates through "
                          f"{frontier.get('last_month')} ({frontier.get('last_month_records')} records "
                          f"in that month, dense through {frontier.get('dense_through')}), so this "
                          f"window is {stale_weeks} weeks behind the frontier")
    else:
        command = (
            f"cd {REPO}/esm_ft/esm_rbd_dapt && "
            f"AS_OF={as_of} ESCAPE_CHANNEL=v3 bash bash/g16_surveillance_acp.sh "
            f"<export_spike.fasta> <export_metadata.tsv> {batch_name}"
        )
        data_path_note = ("operator-supplied Nextclade-aligned export; replace the two placeholders "
                          "with its FASTA and metadata TSV")
    record = {
        "job": "trigger_batch", "kind": "measurement", "status": "prepared" if not dry_run else "dry-run",
        "queued_at": now.isoformat(),
        "trigger": {"kind": "drift_alarm", "as_of": as_of,
                    "n_rising": drift.get("n_rising"), "n_falling": drift.get("n_falling"),
                    "rule": drift.get("rule"), "alarm_reason": drift.get("alarm_reason"),
                    "recent_window": drift.get("recent_weeks"),
                    "baseline_window": drift.get("baseline_window"),
                    "rising_units": drift.get("rising", [])[:40]},
        "batch": {"name": batch_name, "source": source, "slice_start": start_month,
                  "slice_end": end_month, "as_of": as_of, "escape_channel": "v3", "outdir": outdir,
                  "information_boundary": ("AS_OF is the observation date the alarm rests on; the "
                                           "deployed rank stage truncates every frequency series at it"),
                  "data_freshness": {"source": source,
                                     "slicer_last_month": (frontier or {}).get("last_month"),
                                     "slicer_dense_through": (frontier or {}).get("dense_through"),
                                     "slicer_last_month_records": (frontier or {}).get("last_month_records"),
                                     "window_end": end_month, "gap_weeks": stale_weeks,
                                     "window_records": window_records,
                                     "window_months": ({m: (frontier or {}).get("per_month", {}).get(m, 0)
                                                        for m in _month_range(start_month, end_month)}
                                                       if source == "slicer" else {}),
                                     "last_month_right_censored": (
                                         "the window ends at the observation month; the newest weeks "
                                         "of any series are right-censored by submission lag, which is "
                                         "why the trigger follows the series rather than the calendar"),
                                     "min_window_sequences": int(trig["min_window_sequences"]),
                                     "dense_enough": dense_enough, "fresh_enough": fresh_enough,
                                     "max_gap_weeks": int(trig["freshness_max_gap_weeks"]),
                                     "note": data_path_note}},
        "command": command,
        "submission": trig["submission"],
        "no_forecast": trig["no_forecast"],
        "constraint": trig["constraint"],
        "expected_artifacts": ["qc_report.json", "batch_manifest.tsv", "scores.tsv",
                               "escape_channel.json", "risk_rank.json", "surveillance_report.md"],
    }
    status = record["status"]
    if not fresh_enough:
        status = "prepared_STALE_DATA"
        record["status"] = status
        why = []
        if stale_weeks is not None and stale_weeks > int(trig["freshness_max_gap_weeks"]):
            why.append(f"the window ends {end_month} while the slicer reaches only "
                       f"{(frontier or {}).get('last_month')} ({stale_weeks} weeks behind)")
        if not dense_enough:
            why.append(f"the window holds only {window_records} records "
                       f"(< {trig['min_window_sequences']} declared minimum); the slicer is dense "
                       f"through {(frontier or {}).get('dense_through')}")
        record["stale_warning"] = (
            "; ".join(why) + ". The alarm is real and rests on the series' own last week, but the "
            "sequences this batch would score are NOT on disk in usable quantity. Obtain a newer "
            "export (batch_sources.prepared_export) rather than reading this batch as current.")
    if not dry_run:
        with open(QUEUE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        state["last_trigger_as_of"] = as_of
    return {"job": "trigger_batch", "status": status, "as_of": as_of,
            "batch": batch_name, "source": source, "fresh_enough": fresh_enough,
            "gap_weeks": stale_weeks, "window_records": window_records,
            "slicer_last_month": (frontier or {}).get("last_month"),
            "slicer_dense_through": (frontier or {}).get("dense_through"),
            "command": command, "n_rising": drift.get("n_rising"),
            "queue": _rel(QUEUE)}


JOBS = {"weekly_brief": job_weekly_brief,
        "alarm_calibration": job_alarm_calibration,
        "trigger_batch": job_trigger_batch}


# ------------------------------------------------------------------------------------ tick
def tick(now: datetime, dry_run=False, force=None, allow_future=False, control_as_of=None,
         reset=False) -> dict:
    reg = load_registry()
    state = load_json(STATE, {"ticks": 0})
    state.setdefault("last_run", {})
    if reset:
        # A reset silently re-arms every job, so it is recorded: an unattended scheduler must not be
        # able to forget that it was told to forget.
        state["reset"] = {"at": now.isoformat(), "cleared_last_run": sorted(state.get("last_run", {})),
                          "cleared_last_trigger_as_of": state.get("last_trigger_as_of")}
        state["last_run"] = {}
        state.pop("last_trigger_as_of", None)
    if not allow_future:
        # the information boundary for every job in this tick: the series' own last week
        state["series_as_of"] = weekly.load_substitution_series()["coverage"]["end"]
    results = []
    for spec in reg["jobs"]:
        name = spec["job"]
        if force and name != force:
            continue
        last = state["last_run"].get(name)
        due = force == name or last is None or \
            (now - parse_iso(last)) >= timedelta(seconds=period_seconds(spec["every"]))
        if not due:
            results.append({"job": name, "status": "not_due", "last_run": last,
                            "every": spec["every"]})
            continue
        try:
            out = JOBS[name](state, now, dry_run, allow_future=allow_future,
                             force=bool(force), control_as_of=control_as_of)
        except Exception as exc:                                   # a job may not kill the tick
            out = {"job": name, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        out["every"] = spec["every"]
        results.append(out)
        if not dry_run and out["status"] not in ("ERROR", "skip"):
            state["last_run"][name] = now.isoformat()
    state["ticks"] = state.get("ticks", 0) + 1
    state["last_tick"] = now.isoformat()
    if not dry_run:
        save_json(STATE, state)
    return {"tick_at": now.isoformat(), "dry_run": dry_run,
            "series_as_of": state.get("series_as_of"), "results": results}


def main():
    ap = argparse.ArgumentParser(description="CoVEvoAgent scheduler (G37 items 1+2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("tick", help="run everything that is due since the last tick")
    p.add_argument("--now", default=None, help="ISO8601; default = now (UTC)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", default=None, choices=sorted(JOBS),
                   help="ignore this job's cadence timer (its own guards still apply)")
    p.add_argument("--reset", action="store_true",
                   help="clear last-run timestamps first, so a tick's decisions come from the cadence "
                        "alone (testing and after a deliberate re-baseline)")
    p.add_argument("--allow-future", action="store_true",
                   help="do not truncate at the series' last week (replay only)")
    p.add_argument("--control-as-of", default=None)
    p.set_defaults(fn=lambda a: print(json.dumps(
        tick(parse_iso(a.now) if a.now else now_utc(), a.dry_run, a.force, a.allow_future,
             a.control_as_of, a.reset), indent=1, ensure_ascii=False)))

    sub.add_parser("status", help="cadences, last runs, what is due now").set_defaults(
        fn=lambda a: print(json.dumps(status(), indent=1, ensure_ascii=False)))

    p = sub.add_parser("serve", help="tick on a loop (for hosts with no cron)")
    p.add_argument("--interval-minutes", type=int, default=360)
    p.set_defaults(fn=lambda a: serve(a.interval_minutes))

    sub.add_parser("cron-line").set_defaults(fn=lambda a: print(CRON_LINE))
    args = ap.parse_args()
    args.fn(args)


CRON_LINE = ("# every 6 hours — the tick does nothing when nothing is due\n"
             f"0 */6 * * * cd {REPO} && python agent/scheduler/schedule.py tick "
             ">> /tmp/covevoagent_scheduler.log 2>&1")


def status() -> dict:
    reg = load_registry()
    state = load_json(STATE, {})
    now = now_utc()
    rows = []
    for spec in reg["jobs"]:
        last = state.get("last_run", {}).get(spec["job"])
        due = last is None or (now - parse_iso(last)) >= timedelta(seconds=period_seconds(spec["every"]))
        rows.append({"job": spec["job"], "every": spec["every"], "last_run": last, "due_now": due,
                     "what": spec["what"]})
    n_queue = 0
    if QUEUE.exists():
        n_queue = sum(1 for _ in open(QUEUE))
    return {"ticks": state.get("ticks", 0), "last_tick": state.get("last_tick"),
            "series_as_of": state.get("series_as_of"),
            "last_trigger_as_of": state.get("last_trigger_as_of"),
            "last_reset": state.get("reset"),
            "jobs": rows, "queued_jobs": n_queue,
            "install": CRON_LINE,
            "note": ("no scheduler service is installed by this program; the operator installs the "
                     "cron line (or uses `serve`). Nothing here submits GPU work.")}


def serve(interval_minutes: int):
    print(f"scheduler serving every {interval_minutes} min; Ctrl-C to stop", flush=True)
    while True:
        print(json.dumps(tick(now_utc()), ensure_ascii=False), flush=True)
        time.sleep(max(60, interval_minutes * 60))


if __name__ == "__main__":
    main()
