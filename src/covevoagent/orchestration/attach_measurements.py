#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2 — attach the measured pairs to the decision ledger.

§26 recorded deviations on `rbd_extraction` and `v4_target_choice` as `no_measured_effect` because no
scored counterfactual existed. Both have now been measured, so those rows are no longer blanks: this
script folds the two measurement artifacts into `decision_ledger.json` as a `measurement` block per
gate, which is what makes a planner deviation on them gradable.

Run:  python attach_measurements.py   (after measure_extraction_gate.py and measure_target_gate.py)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "decision_ledger.json"
EXTRACTION = HERE / "extraction_gate_measured.json"
TARGET = HERE / "target_gate_measured.json"


def main():
    ledger = json.loads(LEDGER.read_text())
    ex = json.loads(EXTRACTION.read_text()) if EXTRACTION.exists() else None
    tg = json.loads(TARGET.read_text()) if TARGET.exists() else None
    if ex is None or tg is None:
        raise SystemExit("run measure_extraction_gate.py and measure_target_gate.py first")

    ledger["measurements"] = {
        "rbd_extraction": {
            "source": str(EXTRACTION.relative_to(HERE.parent.parent)),
            "method": "the deployed hybrid extractor re-run on every sequence the loop discarded at this gate",
            "measured_pair": {"n_failures": ex["summary"]["n_extraction_failures"],
                              "recoverable": ex["summary"]["recoverable"],
                              "recoverable_and_valid": ex["summary"]["recoverable_and_valid"],
                              "novel_mutations": ex["summary"]["n_novel_mutations_union"]},
            "grading": ("a `fallback_pairwise_aligned` or `accept_partial_with_flag` deviation earns credit "
                        "only if recoverable_and_valid > 0 AND novel_mutations > 0"),
            "verdict": ex["summary"]["verdict"],
        },
        "v4_target_choice": {
            "source": str(TARGET.relative_to(HERE.parent.parent)),
            "method": ("origin background matched against each trained target's own DMS background sequence "
                       "(identity >= 0.95), then escape coverage and paired score shifts measured"),
            "measured_pair": tg["summary"]["measured_pairs"],
            "matching": tg["identity_to_trained_backgrounds"],
            "grading": ("a `v4_if_target_given` deviation earns credit only if gains_escape_coverage > 0 or "
                        "the paired score shift is material; losing coverage is a negative"),
            "verdict": tg["summary"]["verdict"],
        },
    }
    for batch in ledger["batches"].values():
        for row in batch["rows"]:
            if row["gate"] in ledger["measurements"]:
                m = ledger["measurements"][row["gate"]]
                row["measured_now"] = True
                row["measurement_verdict"] = m["verdict"]
                row["measured_pair"] = m["measured_pair"]
    LEDGER.write_text(json.dumps(ledger, indent=1), encoding="utf-8")
    print("attached measured pairs to gates:", list(ledger["measurements"]))
    for g, m in ledger["measurements"].items():
        print(f"  {g}: {m['measured_pair']}")
        print(f"      verdict: {m['verdict'][:110]}")


if __name__ == "__main__":
    main()
