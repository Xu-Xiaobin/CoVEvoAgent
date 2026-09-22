# G37 ①+② — executed 2026-09-16

The last two items of G37, and with them the automation gap the §33 audit named: *"a scheduler plus a
trigger, not research."* Both are here, and the second one carries the constraint the audit also
named — **the trigger may start a measurement and may never issue a forecast.**

No model was retrained and no batch was scored. The deployed tick produced a brief, a calibration
result and one prepared job.

## ① Scheduler — `schedule.py`

Every invocation is a **tick**: read `state.json`, decide what is due since the last tick, do the
cheap work, write the state back. Ticks are therefore idempotent and can be driven by cron, a systemd
timer, or `--serve` (a sleep loop); `--now` makes a tick reproducible for tests. **Nothing installs a
service** — the program prints the one line the operator owns:

```
0 */6 * * * cd "$COVEVOAGENT_ROOT" && python -m covevoagent.scheduler.schedule tick >> /tmp/covevoagent_scheduler.log 2>&1
```

| job | cadence | what | why this cadence |
|---|---|---|---|
| `weekly_brief` | 7 d | render the dated L2 brief from `agentkit/weekly.py`, truncated at the series' own last week | the brief previously had **no caller at all**: `run_weekly.py` produced one only when a human typed the command |
| `alarm_calibration` | 90 d | sensitivity/specificity of the drift alarm on injected drift | deliberately **not** weekly: re-verifying the same operating point on every tick is waste and invites reading noise as re-validation |
| `trigger_batch` | 1 d | when the declared alarm fires on a new observation, queue a prepared G16 batch | item ② |

`--force` ignores a job's **cadence timer only**. Guards are not cadences: the trigger's hysteresis
still applies under `--force` (see the defect below).

## ② Wired trigger

It evaluates the **same** `weekly.drift()` the brief reports — one detector, two consumers, so the
alarm cannot mean two things in two places.

* **The alarm is the only entry point.** No alarm → `no_alarm`, nothing queued. There is no path from
  "a batch looks interesting" to a job.
* **Hysteresis.** One job per observation date (`state.last_trigger_as_of`); a second tick returns
  `already_acted` and the queue does not grow. Re-arming requires a new observation date or an
  explicit `--reset`.
* **It never scores.** The queued command invokes the loop's ACP driver and stops there; GPU work
  stays the operator's submission, per the project's standing division of labour.
* **It states its own information boundary.** `AS_OF = the observation date`, which the deployed
  `rank` stage now truncates every frequency series at (G37 ③), so the batch cannot be read against
  data it predates.

### The no-forecast rule, made checkable

The alarm is phrased as an observation over declared windows. The job record carries
`kind: "measurement"`, `no_forecast: true`, and the constraint text verbatim:

> measurement only: the alarm states that the MEASURED share of these units rose between the declared
> recent and baseline windows. It is not a forecast, it does not say any unit will dominate, and the
> batch it triggers only scores sequences that already exist.

`test_scheduler.py` asserts these three things and that the emitted command contains no scoring step,
so a later edit cannot quietly drop the rule.

## Data source and freshness — declared, then measured

The registry declares two sources and the gate that picks between them:

| source | reaches | use when |
|---|---|---|
| `slicer` (default) | `esm_ft/data_processing/output/tables/01_clean_metadata.tsv` | no newer export has landed |
| `prepared_export` | the export's own last date | genuinely new sequences exist — **the only path that moves the frontier** |

The slicer's frontier is **measured from the table it reads**, not trusted from a docstring (the
script's own header says "through 2025-07", which is where its *dense* history ends but not where the
table ends). Measured 2026-09-16:

| quantity | value |
|---|---|
| table rows with a collection month | 17,587,578 |
| last month | **2026-04** — and only **762 records** |
| dense through | **2026-01** |
| 2025-10 … 2025-12 | 17,378 / 10,434 / 9,837 |

A frontier month with 762 records is not a frontier: it would produce a thin batch while looking
current. Two conditions therefore gate the trigger — `gap_weeks` ≤ 8 and `window_records` ≥ 500 — and
failing either yields `prepared_STALE_DATA` with the reason spelled out, because the honest statement
is "the alarm is real but the sequences to score are not on disk", not a batch that reads as current.

## First deployed tick (2026-09-16)

```
weekly_brief        ok    brief 2026-04-26, alarm=True, 21 units rising (threshold 20)
alarm_calibration   ok    fires on injected drift, silent on control and small injection
trigger_batch       prepared  sched_202601_202604, 22,497 records, fresh_enough=true
```

Queued job: window 2026-01 → 2026-04 (9,690 / 7,290 / 4,755 / 762 records), `AS_OF=2026-04-26`,
`ESCAPE_CHANNEL=v3`, status `prepared`. A second tick immediately afterwards returns `already_acted`
and the queue stays at one line.

## Verification

`test_scheduler.py` — **32/32 PASS**, on scratch state so the deployed queue is never touched:
cadence (runs when due, `not_due` 6 h later, due 7 d later), idempotence (a repeated tick at the same
instant does not move the state), hysteresis, `no_alarm → nothing queued`, the trigger never reading
past the series, the rule being the declared one, job-record content (measurement kind, no-forecast
flag, verbatim constraint, command contents), source policy and the measured frontier, and the
calibration job.

**A third hazard found while deploying, and closed:** `--reset` silently re-arms every job, and the
first version left no trace of having done so — an unattended scheduler must not be able to forget that
it was told to forget. Resets are now recorded (`state.reset`: when, which timers were cleared, and
what `last_trigger_as_of` was) and reported by `status`, so a re-armed clock is visible instead of
implied. Verified after the fix: a tick revives both stale jobs and the immediately following tick
reports all three `not_due`, with the queue unchanged at one line.

**Two defects caught by these tests, kept visible:**

1. **`--force` could queue a duplicate batch.** The hysteresis guard consulted the force flag, so
   `--force` re-queued the same observation. A guard is not a cadence — the override now only bypasses
   the timer, and the test asserts the queue does not grow.
2. **A note interpolated the whole frontier histogram** (~4,000 characters) where it meant two
   numbers; the job record is now 178 characters for that field.

## Files

* `agent/scheduler/schedule.py` — scheduler, jobs, trigger, CLI (`tick`/`status`/`serve`/`cron-line`).
* `agent/scheduler/test_scheduler.py` — the 32 checks above.
* `agent/scheduler/registry.json` — cadences, trigger parameters, source policy (**tracked**).
* `state.json`, `queue.jsonl`, `alarm_calibration.json` — runtime artifacts (**gitignored**).
