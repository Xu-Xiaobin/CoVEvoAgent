#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G37 items 3+4 — machine-checkable probes, the form G31 uses everywhere else.

Two declared policies must be visible in the artifacts, not just in the CLI:

  * **information boundary** — every ranked batch states the cutoff it truncated at, and every
    per-mutation `g11_latest_freq` is consistent with it: non-null only when the mutation has an
    observation at or before the cutoff, and never a later week. A null with
    `g11_coverage = no_observation_by_cutoff` is the honest answer and must not be a 0.
  * **escape channel** — the channel the ranking used is declared, matches the column that exists in
    `scores.tsv`, and is not silently swapped for the other channel.

Batches produced before 2026-09-16 predate both declarations; they are reported as `PRE_DECLARATION`
(not as failures) because their artifacts are published and are not rewritten — see
`legacy_batch_boundaries.json` for what their boundary would have been.

Usage:  python verify_policies.py [--dir <surveillance_loop dir>] [--strict]
        --strict exits non-zero if any batch is PRE_DECLARATION (use on new batches).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from covevoagent import paths

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_DIR = paths.output_dir() / "surveillance_loop"
V3_COL = "v3_LY_CoV1404_escape"


def day(text):
    t = str(text or "")[:10]
    try:
        return tuple(int(x) for x in t.split("-"))
    except Exception:
        return None


def scores_columns(batch: Path):
    f = batch / "scores.tsv"
    if not f.exists():
        return None
    with open(f) as fh:
        return next(csv.reader(fh, delimiter="\t"))


def check_batch(batch: Path) -> dict:
    rr = batch / "risk_rank.json"
    if not rr.exists():
        return {"batch": batch.name, "status": "SKIP", "why": "no risk_rank.json"}
    payload = json.loads(rr.read_text())
    meta = payload.get("batch", {})
    res = {"batch": batch.name, "status": "PASS", "fails": [], "notes": []}

    cutoff = meta.get("frequency_cutoff")
    decl = meta.get("escape_channel_declaration")
    if cutoff is None or decl is None:
        res["status"] = "PRE_DECLARATION"
        res["notes"].append("produced before the declarations existed; artifacts not rewritten")
        return res

    res["cutoff"] = cutoff.get("as_of")
    res["channel"] = decl.get("channel")

    # ---- probe 1: every exposed frequency is consistent with the declared cutoff ----
    as_of = cutoff.get("as_of")
    bad_null, bad_week, zero_as_null, n_by, n_future = [], [], [], 0, 0
    for r in payload.get("all_mutations", []):
        kind, freq, wk = r.get("g11_coverage"), r.get("g11_latest_freq"), r.get("g11_last_week")
        if kind == "by_cutoff":
            n_by += 1
            if freq is None or wk is None:
                bad_null.append(r["mutation"])
            elif day(as_of) and day(wk) and day(wk) > day(as_of):
                bad_week.append(f"{r['mutation']}@{wk}")
        elif kind == "no_observation_by_cutoff":
            n_future += 1
            if freq is not None:
                zero_as_null.append(r["mutation"])
        elif kind != "not_in_series":
            res["fails"].append(f"{r['mutation']}: unknown coverage kind {kind!r}")
    if bad_null:
        res["fails"].append(f"{len(bad_null)} mutations marked by_cutoff without a frequency: {bad_null[:5]}")
    if bad_week:
        res["fails"].append(f"{len(bad_week)} frequencies observed AFTER the cutoff: {bad_week[:5]}")
    if zero_as_null:
        res["fails"].append(f"{len(zero_as_null)} unobserved-by-cutoff mutations carry a number "
                            f"instead of null: {zero_as_null[:5]}")
    res["notes"].append(f"coverage: {n_by} by_cutoff, {n_future} no_observation_by_cutoff")

    # ---- probe 2: the declared channel exists in the scores file and is the one used ----
    cols = scores_columns(batch)
    if cols is None:
        res["fails"].append("no scores.tsv to check the declared channel against")
    else:
        want = V3_COL if decl.get("channel") == "v3" else f"v4_escape_{decl.get('target')}"
        if want not in cols:
            res["fails"].append(f"declared channel {decl.get('channel')} needs column {want!r}, "
                                f"scores.tsv has {cols}")
        if meta.get("escape_channel") != want:
            res["fails"].append(f"batch.escape_channel={meta.get('escape_channel')!r} != declared {want!r}")
        # both channels in one file would mean one of them was never declared
        v4_cols = [c for c in cols if c.startswith("v4_escape_")]
        if decl.get("channel") == "v3" and v4_cols:
            res["fails"].append(f"v3 declared but the scores file also carries {v4_cols}")
    sidecar = batch / "escape_channel.json"
    if not sidecar.exists():
        res["fails"].append("escape_channel.json not written by the score stage")
    else:
        side = json.loads(sidecar.read_text())
        if side.get("channel") != decl.get("channel"):
            res["fails"].append(f"escape_channel.json says {side.get('channel')!r}, "
                               f"risk_rank.json says {decl.get('channel')!r}")
    if cutoff.get("as_of_source") == "batch manifest (max collection_date)":
        res["notes"].append("cutoff derived from the batch manifest (not overridden by --as-of)")
    if cutoff.get("allow_future"):
        res["fails"].append("allow_future is set — frequencies are NOT batch-date information")

    if res["fails"]:
        res["status"] = "FAIL"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero when any batch is PRE_DECLARATION")
    args = ap.parse_args()

    root = Path(args.dir)
    batches = sorted({p.parent for p in root.rglob("risk_rank.json")})
    if not batches:
        print(f"no risk_rank.json under {root}")
        return 1
    results = [check_batch(b) for b in batches]
    for r in results:
        mark = {"PASS": "ok  ", "FAIL": "FAIL", "PRE_DECLARATION": "pre ", "SKIP": "skip"}[r["status"]]
        print(f"  [{mark}] {r['batch']:34} {r.get('channel', '-'):10} cutoff={r.get('cutoff', '-')}")
        for f in r["fails"]:
            print(f"           ! {f}")
        for n in r["notes"]:
            print(f"           . {n}")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_pre = sum(1 for r in results if r["status"] == "PRE_DECLARATION")
    n_pass = sum(1 for r in results if r["status"] == "PASS")
    print(f"\n{n_pass} PASS / {n_fail} FAIL / {n_pre} PRE_DECLARATION "
          f"({len(results)} batches checked)")
    if n_fail:
        return 1
    if args.strict and n_pre:
        print("--strict: pre-declaration batches present")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
