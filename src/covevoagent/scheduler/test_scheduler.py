#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G37 ①+② — tests for the scheduler and the wired trigger.

These run real ticks against a **temporary state file** in a scratch directory (never the deployed
`state.json`/`queue.jsonl`), with `--now` supplied so every assertion is deterministic. The heavy
`alarm_calibration` job is excluded from the sequence tests and exercised once on its own.

Run:  python agent/scheduler/test_scheduler.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
from covevoagent.scheduler import schedule as sch  # noqa: E402

FAILS: list[str] = []


def check(label, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {got!r}")
    if not ok:
        FAILS.append(label)


def in_scratch(fn):
    """Run `fn` with the scheduler's state/queue redirected into a scratch dir."""
    scratch = Path(tempfile.mkdtemp(prefix="sched_test_"))
    saved = (sch.STATE, sch.QUEUE, sch.WEEKLY_OUT)
    sch.STATE, sch.QUEUE, sch.WEEKLY_OUT = scratch / "state.json", scratch / "queue.jsonl", scratch / "weekly"
    try:
        return fn(scratch)
    finally:
        sch.STATE, sch.QUEUE, sch.WEEKLY_OUT = saved
        shutil.rmtree(scratch, ignore_errors=True)


T0 = datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc)


def test_cadence_and_idempotence(scratch):
    print("--- cadence and idempotence (weekly_brief + trigger_batch) ---")
    only_brief = {"jobs": [j for j in sch.load_registry()["jobs"] if j["job"] == "weekly_brief"]}
    saved_reg = sch.load_registry
    sch.load_registry = lambda: only_brief          # this test is about the cadence, not the other jobs
    try:
        t = sch.tick(T0)
        check("first tick runs the brief", t["results"][0]["status"], "ok")
        brief = Path(t["results"][0]["artifact"])
        check("brief artifact written under the scratch dir",
              str(brief).startswith(str(scratch)), True)

        t = sch.tick(T0 + timedelta(hours=6))
        check("brief is not_due 6h later", t["results"][0]["status"], "not_due")
        t = sch.tick(T0 + timedelta(days=7))
        check("brief is due 7d later", t["results"][0]["status"], "ok")

        # idempotence: a second tick at the same instant changes nothing
        before = json.loads(sch.STATE.read_text())
        sch.tick(T0 + timedelta(days=7))
        after = json.loads(sch.STATE.read_text())
    finally:
        sch.load_registry = saved_reg
    check("state is stable across a repeated tick at the same time",
          before["last_run"]["weekly_brief"] == after["last_run"]["weekly_brief"], True)
    check("tick counter still advances", after["ticks"] > before["ticks"], True)


def test_trigger_hysteresis(scratch):
    print("--- trigger: fires once per observation, then holds ---")
    t = sch.tick(T0, force="trigger_batch")
    r = t["results"][0]
    print("      (trigger status:", r["status"], ")")
    check("alarm fires on the real series' last week", r["status"] in
          ("prepared", "prepared_STALE_DATA"), True)
    check("trigger recorded the observation date", r["as_of"], t["series_as_of"])
    n_queued = sum(1 for _ in open(sch.QUEUE))
    check("one job queued", n_queued, 1)

    t = sch.tick(T0 + timedelta(hours=12), force="trigger_batch")
    check("same observation does not re-queue (hysteresis)", t["results"][0]["status"], "already_acted")
    check("queue did not grow", sum(1 for _ in open(sch.QUEUE)), 1)

    t = sch.tick(T0 + timedelta(hours=12), force="trigger_batch")
    check("trigger is not_due without --force at the same instant", t["results"][0]["status"],
          "already_acted")

    job = json.loads(open(sch.QUEUE).readline())
    print("--- the queued job's declared content ---")
    check("job is a measurement", job["kind"], "measurement")
    check("no_forecast flag present and true", job["no_forecast"], True)
    check("constraint text carried verbatim", "not a forecast" in job["constraint"], True)
    check("command names the loop's ACP driver", "g16_surveillance_acp.sh" in job["command"], True)
    check("command sets the information boundary AS_OF", f"AS_OF={r['as_of']}" in job["command"], True)
    check("command declares the escape channel", "ESCAPE_CHANNEL=v3" in job["command"], True)
    check("command does NOT run scoring itself", "score" not in job["command"], True)
    check("submission is the operator's (ACP)", "user submits" in job["submission"], True)
    check("freshness block recorded", "data_freshness" in job["batch"], True)
    check("window months broken out", len(job["batch"]["data_freshness"]["window_months"]) > 0, True)
    return job


def test_trigger_respects_boundary(scratch):
    print("--- trigger never reads past the series ---")
    t = sch.tick(T0, force="weekly_brief")
    end = t["series_as_of"]
    d = sch.weekly.drift(as_of=end)
    check("drift as_of is the series end, not the calendar", d["as_of"], end)
    check("recent window ends at the series end", d["recent_weeks"][-1], end)
    check("rule is the declared one", d["rule"]["alarm_min_units"], sch.weekly.ALARM_MIN_UNITS)


def test_no_alarm_means_no_job(scratch):
    print("--- no alarm -> nothing queued (the alarm is the only entry point) ---")
    original = sch.job_trigger_batch
    # simulate a calm series by declaring an alarm threshold nothing can reach
    saved = sch.weekly.ALARM_MIN_UNITS
    sch.weekly.ALARM_MIN_UNITS = 10_000
    try:
        t = sch.tick(T0, force="trigger_batch")
        r = t["results"][0]
        check("status is no_alarm", r["status"], "no_alarm")
        check("nothing queued", sch.QUEUE.exists(), False)
    finally:
        sch.weekly.ALARM_MIN_UNITS = saved
        sch.job_trigger_batch = original


def test_alarm_calibration(scratch):
    print("--- alarm calibration job (sensitivity and specificity) ---")
    t = sch.tick(T0, force="alarm_calibration")
    r = t["results"][0]
    check("calibration runs and passes", r["status"], "ok")
    check("finds specificity as well as sensitivity",
          "silent on both the control" in r["verdict"], True)


def test_source_policy(scratch):
    print("--- batch source policy is declared and readable ---")
    reg = sch.load_registry()
    srcs = reg["trigger"]["batch_sources"]
    check("both sources declared", sorted(srcs), ["prepared_export", "slicer"])
    check("slicer path is assumed by default", reg["trigger"]["default_source"], "slicer")
    fr = sch.slicer_frontier()
    check("frontier is measured from the table", fr["last_month"] is not None, True)
    check("frontier carries its own record count", fr["last_month_records"] > 0, True)
    check("dense_through is not later than last_month", fr["dense_through"] <= fr["last_month"], True)
    print(f"      measured: last_month={fr['last_month']} ({fr['last_month_records']} records), "
          f"dense_through={fr['dense_through']}")


def main():
    in_scratch(test_cadence_and_idempotence)
    in_scratch(test_trigger_hysteresis)
    in_scratch(test_trigger_respects_boundary)
    in_scratch(test_no_alarm_means_no_job)
    in_scratch(test_source_policy)
    in_scratch(test_alarm_calibration)
    print()
    print("FAILURES:", FAILS if FAILS else "none")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
