#!/usr/bin/env python3
"""Recompute the audit aggregates from the frozen per-card reports.

No API access is needed. Each ``*_3SEED_*.json`` file stores the per-card
predictions, the reference labels and the raw model outputs, so the numbers
reported in the manuscript can be recomputed and checked against the stored
summaries.

Usage
-----
    python experiments/score_reports.py            # table + consistency check
    python experiments/score_reports.py --strict   # exit 1 on any mismatch

Scoring rules
-------------
C3-real-v3 (multi-source reasoning)
    exact = 1 when the chosen action equals the reference action; the reported
    metric is the mean of ``exact`` over cards and repeats ("action_accuracy").

C5-real-v6 (real-error audit)
    exact = 1 when the predicted defect-claim set equals the reference set.
    clean_fpr = fraction of clean cards with a non-empty prediction.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 5e-4


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def score_c3(records: list[dict]) -> dict:
    n = len(records)
    return {"n": n, "exact": sum(r["exact"] for r in records) / n}


def score_c5(records: list[dict]) -> dict:
    n = len(records)
    clean = [r for r in records if r["clean"]]
    return {
        "n": n,
        "exact": sum(r["metrics"]["exact"] for r in records) / n,
        "clean_fpr": (
            sum(1 for r in clean if not r["metrics"]["exact"]) / len(clean)
            if clean else None
        ),
    }


def stored_c3(summary: dict, mode: str) -> dict:
    cond = summary["conditions"][mode]
    return {"n": cond["n"], "exact": cond["action_accuracy"]}


def stored_c5(summary: dict, mode: str) -> dict:
    cond = summary["metrics"][mode]["overall"]
    return {"n": cond["n"], "exact": cond["exact"], "clean_fpr": cond["clean_fpr"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if a recomputed value differs from the summary")
    args = ap.parse_args()

    experiments = {
        "c3_real_v3": (score_c3, stored_c3),
        "c5_real_v6": (score_c5, stored_c5),
    }
    failures = 0
    for exp, (score_fn, stored_fn) in experiments.items():
        reports = sorted((HERE / exp / "reports").glob("*_3SEED_*.json"))
        if not reports:
            print(f"[warn] no 3-seed reports under {exp}/reports", file=sys.stderr)
            continue
        print(f"\n{exp}")
        print(f"  {'report':<42} {'mode':<10} {'n':>4} {'exact':>7} {'FPR':>7}  check")
        for path in reports:
            doc = load(path)
            records = doc["records"]
            mode = records[0]["mode"]
            got = score_fn(records)
            want = stored_fn(doc["summary"], mode)
            ok = abs(got["exact"] - want["exact"]) <= TOL
            if "clean_fpr" in got:
                ok = ok and (
                    got["clean_fpr"] is None
                    or abs(got["clean_fpr"] - want["clean_fpr"]) <= TOL
                )
            ok = ok and got["n"] == want["n"]
            failures += 0 if ok else 1
            fpr = f"{got['clean_fpr']:.4f}" if got.get("clean_fpr") is not None else "--"
            print(f"  {path.name:<42} {mode:<10} {got['n']:>4} "
                  f"{got['exact']:>7.4f} {fpr:>7}  {'OK' if ok else 'MISMATCH'}")

    if failures:
        print(f"\n{failures} report(s) do not match their stored summary")
        return 1 if args.strict else 0
    print("\nAll recomputed aggregates match the stored summaries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
