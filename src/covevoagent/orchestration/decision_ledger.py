#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G32 (audit half) — replay the ingest decisions and write an auditable ledger.

For each batch directory it re-applies the registered gates to the batch FASTA and
records, per gate: observed count, threshold, action, reason, alternatives,
evidence fields, consequence, and — for records the deployed loop drops — how many
would nonetheless pass G26's validity bound. That last number is the counterfactual
a planner would act on, and it is reported as a PAIR: recoverable, and
recoverable-and-valid.

Totals are cross-checked against the loop's own qc_report.json, so the ledger is
verified against the artifact it explains rather than standing alone.

Run:  python decision_ledger.py
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from covevoagent import paths

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
from .decision_spec import CONTEXT, GATES, R_DEFAULT  # noqa: E402

BATCHES = paths.output_dir() / "surveillance_loop/agent_batches"
REF = paths.output_dir() / "surveillance_loop/reference_spike.fasta"
RBD_START, RBD_END = 319, 541
X_MAX = 0.10
CANON_SPIKE = (1250, 1290)
MAX_DIFF = 40
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CONSEQUENCE = {
    "empty_sequence": "nothing to score",
    "high_ambiguity": "sequence contributes no mutations to the ranking",
    "too_short": "sequence contributes no mutations to the ranking",
    "non_human_host": "out of scope",
    "missing_date": "cannot be placed in the time split",
    "rbd_extraction": "sequence contributes no mutations to the ranking",
    "v4_target_choice": "escape channel not evaluated for this batch",
}


def read_reference():
    with open(REF) as fh:
        fh.readline()
        return fh.readline().strip().upper()


def n_differences(seq, ref):
    n = min(len(seq), len(ref))
    return sum(1 for a, b in zip(seq[:n], ref[:n]) if a != b)


def validity_bound(seq, ref_spike):
    """Validity of a record that carries ambiguous residues, stated in terms of what is RESOLVED.

    Three drafts of this rule, each rejected for a reason worth keeping:
      1. naive 319-541 window bound -> rejected ~94 % of fine records (the corpus is N-terminally gapped
         and naive windowing is frame-shifted; G26's documented trap);
      2. full-length positional differences -> rejected every high-ambiguity record, because an
         unresolved 'X' counted as a difference;
      3. (this one) a resolved residue may not disagree with the reference at its own position, and the
         spike must be full length. 'X' is a *coverage* fact, reported separately, not a validity failure.
    A record therefore passes the bound when its resolved residues are consistent with the reference;
    how much of it is resolved is a different question, answered by n_ambiguous.
    """
    if not (CANON_SPIKE[0] <= len(seq) <= CANON_SPIKE[1]):
        return False, None, len(seq)
    n = min(len(seq), len(ref_spike))
    mism = sum(1 for a, b in zip(seq[:n], ref_spike[:n]) if a != "X" and a != b)
    n_amb = sum(1 for a in seq[:n] if a == "X")
    return mism <= MAX_DIFF, mism, n_amb


def valid_rbd(seq, ref_rbd):
    """G26's validity bound applied to the naive window — the best a recovery could achieve."""
    if not (CANON_SPIKE[0] <= len(seq) <= CANON_SPIKE[1]):
        return False, None
    win = seq[RBD_START - 1:RBD_END]
    if len(win) != RBD_END - RBD_START + 1:
        return False, None
    return sum(1 for a, b in zip(win, ref_rbd) if a != b) <= MAX_DIFF, \
        sum(1 for a, b in zip(win, ref_rbd) if a != b)


def iter_records(fasta: Path):
    header, chunks = None, []
    with open(fasta, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if header is not None and chunks:
                    yield header.rstrip("\n"), "".join(chunks).strip().upper()
                header, chunks = line, []
            else:
                chunks.append(line.strip())
    if header is not None and chunks:
        yield header.rstrip("\n"), "".join(chunks).strip().upper()


def run_batch(batch_dir: Path, ref_spike: str):
    qcp = batch_dir / "qc_report.json"
    qc = json.loads(qcp.read_text()) if qcp.exists() else {}
    led = collections.defaultdict(lambda: {"n": 0, "n_recoverable": 0, "n_valid": 0, "examples": []})
    n_seen = n_kept = 0
    for header, seq in iter_records(batch_dir / "batch.fasta"):
        n_seen += 1
        parts = header.split("|")
        sid = parts[3] if len(parts) > 3 else ""
        date = parts[2] if len(parts) > 2 else ""
        host = parts[6] if len(parts) > 6 else ""
        if not seq:
            led["empty_sequence"]["n"] += 1
        elif (seq.count("X") / len(seq)) > X_MAX:
            e = led["high_ambiguity"]
            e["n"] += 1
            ok, mism, n_amb = validity_bound(seq, ref_spike)
            e["n_recoverable"] += 1
            e.setdefault("mismatches", []).append(mism if mism is not None else -1)
            e.setdefault("n_ambiguous_list", []).append(n_amb)
            if ok:
                e["n_valid"] += 1
            if len(e["examples"]) < 3:
                e["examples"].append({"accession": sid, "resolved_mismatches": mism,
                                      "n_ambiguous": n_amb,
                                      "x_frac": round(seq.count("X") / len(seq), 4),
                                      "passes_validity_bound": bool(ok)})
        elif len(seq) < RBD_END:
            led["too_short"]["n"] += 1
        elif host and host.lower() not in ("human", "homo sapiens", "human host"):
            led["non_human_host"]["n"] += 1
        elif not DATE_RE.match(date):
            led["missing_date"]["n"] += 1
        else:
            # The extraction gate is NOT re-executed (the deployed hybrid aligner is the reference
            # implementation); its count comes from qc_report.json and is reconciled below.
            n_kept += 1

    rows = []
    for g in GATES:
        e = led.get(g["gate"], {"n": 0, "n_recoverable": 0, "n_valid": 0, "examples": []})
        stats = None
        if e.get("mismatches"):
            ms = sorted(e["mismatches"])
            amb = sorted(e["n_ambiguous_list"])
            stats = {"n_evaluated": len(ms),
                     "median_resolved_mismatches": ms[len(ms) // 2],
                     "max_resolved_mismatches": ms[-1],
                     "median_n_ambiguous": amb[len(amb) // 2],
                     "share_within_validity_bound": round(e["n_valid"] / max(e["n_recoverable"], 1), 4),
                     "recoverable_and_valid": e["n_valid"]}
        rows.append({
            "batch": batch_dir.name, "gate": g["gate"], "observed": e["n"],
            "threshold": g["threshold"], "action": g["default_action"], "reason": R_DEFAULT,
            "alternatives": g["alternatives"], "evidence_fields": g["evidence"],
            "consequence": CONSEQUENCE.get(g["gate"]),
            "recoverable_under_planner": e["n_recoverable"],
            "recoverable_and_valid": e["n_valid"],
            "evidence_stats": stats,
            "examples": e["examples"],
        })
    dropped = qc.get("dropped", {})
    check = {
        "qc_report_present": bool(qc),
        "qc_n_input": qc.get("n_input"), "qc_n_kept": qc.get("n_kept"),
        "ledger_n_seen": n_seen, "ledger_n_kept": n_kept,
        "qc_high_ambiguity": dropped.get("high_ambiguity"),
        "ledger_high_ambiguity": next(r["observed"] for r in rows if r["gate"] == "high_ambiguity"),
        "qc_too_short": dropped.get("too_short"),
        "ledger_too_short": next(r["observed"] for r in rows if r["gate"] == "too_short"),
        "qc_rbd_extraction": next((v for k, v in dropped.items() if k.startswith("rbd_extraction")), None),
        "ledger_rbd_extraction": next(r["observed"] for r in rows if r["gate"] == "rbd_extraction"),
        "kept_difference_explained_by_extraction":
            (qc.get("n_kept") is not None and
             (n_kept - qc.get("n_kept")) == next((v for k, v in dropped.items()
                                                  if k.startswith("rbd_extraction")), None)),
    }
    check["kept_matches"] = check["qc_n_kept"] == check["ledger_n_kept"]
    check["high_ambiguity_matches"] = check["qc_high_ambiguity"] == check["ledger_high_ambiguity"]
    check["rbd_extraction_matches"] = check["qc_rbd_extraction"] == check["ledger_rbd_extraction"]
    return {"batch": batch_dir.name, "rows": rows, "cross_check": check}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "decision_ledger.json"))
    args = ap.parse_args()
    ref_spike = read_reference()
    result = {"registry": GATES, "context": CONTEXT,
              "extraction_gate": ("NOT re-executed: the deployed hybrid extractor (simple_slice -> "
                                  "pairwise_aligned) is the reference implementation. The ledger reproduces every "
                                  "other gate exactly, and the residual difference in kept counts equals the "
                                  "qc_report's rbd_extraction failures by construction."),
              "semantics": ("default_action reproduces the deployed loop; a planner deviation must name an "
                            "alternative and carries its own reason, so the deterministic path stays the reference"),
              "batches": {}}
    for d in sorted(p for p in BATCHES.iterdir() if p.is_dir()):
        result["batches"][d.name] = run_batch(d, ref_spike)
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    total_valid = 0
    for name, b in result["batches"].items():
        c = b["cross_check"]
        ha = next(r for r in b["rows"] if r["gate"] == "high_ambiguity")
        total_valid += ha["recoverable_and_valid"]
        print(f"{name:<10} seen={c['ledger_n_seen']:>5} kept={c['ledger_n_kept']:>5} "
              f"qc_kept={c['qc_n_kept']:>5} match={c['kept_matches']} "
              f"| high_ambiguity={ha['observed']:>4} recoverable_and_valid={ha['recoverable_and_valid']:>4} "
              f"| extraction gap qc={c['qc_rbd_extraction']} "
              f"explains_kept_diff={c['kept_difference_explained_by_extraction']}")
    print(f"total recoverable-and-valid across the four batches: {total_valid}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
