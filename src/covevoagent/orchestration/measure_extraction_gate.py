#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2 (part 1) — give the `rbd_extraction` gate a measured pair.

§26 left this gate as `no_measured_effect`: the ledger does not re-execute the deployed hybrid
extractor, so a planner deviation here could not be graded. This script closes that by running the
**deployed** extractor (`prepare_rbd_aligned.extract_rbd`, mode `hybrid` = simple_slice ->
pairwise_aligned) on exactly the sequences the loop discarded at that gate, and counting:

  * `recoverable`  — sequences for which the extractor returns status ok AND mapping_complete;
  * `recoverable_and_valid` — of those, the ones that also satisfy G26's validity bound on the
    **full-length** sequence (canonical spike length, resolved residues consistent with the reference);
  * `adds_novel_mutations` — mutations in the recovered set that the deployed risky table does not
    already contain. This is the number that decides whether a deviation is worth taking, and §26's
    measured-pair convention says it must be reported as a pair, not a single count.

Run:  python measure_extraction_gate.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ROOT = REPO / "esm_ft/esm_rbd_dapt"

from covevoagent.evaluation.prepare_rbd_aligned import (  # noqa: E402
    DEFAULT_SUSPICIOUS_PREFIXES, extract_rbd, read_reference_from_fasta)
from covevoagent.data_prep.build_spike_datasets import normalize_sequence  # noqa: E402

BATCHES = ROOT / "output/surveillance_loop/agent_batches"
REF_CACHE = ROOT / "output/surveillance_loop/reference_spike.fasta"
RBD_START, RBD_END = 319, 541
X_MAX = 0.10
CANON_SPIKE = (1250, 1290)
MAX_DIFF = 40
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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


def validity_bound(seq: str, ref: str):
    """Same bound as the decision ledger: resolved residues vs the reference, X is a coverage fact."""
    if not (CANON_SPIKE[0] <= len(seq) <= CANON_SPIKE[1]):
        return False, None, len(seq)
    n = min(len(seq), len(ref))
    mism = sum(1 for a, b in zip(seq[:n], ref[:n]) if a != "X" and a != b)
    n_amb = sum(1 for a in seq[:n] if a == "X")
    return mism <= MAX_DIFF, mism, n_amb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "extraction_gate_measured.json"))
    args = ap.parse_args()

    ref_spike = read_reference_from_fasta(str(REF_CACHE), None)[1]
    ref_rbd = ref_spike[RBD_START - 1:RBD_END]
    result = {"extractor": "prepare_rbd_aligned.extract_rbd (extraction_mode='hybrid')",
              "validity_bound": {"spike_length_range": list(CANON_SPIKE),
                                 "max_resolved_mismatches": MAX_DIFF,
                                 "note": "X counted as coverage, not as a mismatch"},
              "batches": {}}

    for bdir in sorted(p for p in BATCHES.iterdir() if p.is_dir()):
        # mutations the deployed risk table already has
        have = set()
        man = bdir / "batch_manifest.tsv"
        if man.exists():
            with open(man) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    for m in filter(None, (r.get("mutations") or "").split(";")):
                        have.add(m)
        n_fail = 0
        n_ok = n_valid = 0
        novel = set()
        reasons = collections.Counter()
        methods = collections.Counter()
        examples = []
        for header, seq in iter_records(bdir / "batch.fasta"):
            parts = header.split("|")
            date = parts[2] if len(parts) > 2 else ""
            host = parts[6] if len(parts) > 6 else ""
            sid = parts[3] if len(parts) > 3 else ""
            if not seq or not DATE_RE.match(date):
                continue
            if host and host.lower() not in ("human", "homo sapiens", "human host"):
                continue
            s = normalize_sequence(seq)
            if not s or (s.count("X") / len(s)) > X_MAX or len(s) < RBD_END:
                continue
            # this is a sequence the loop would hand to the extractor
            ext = extract_rbd(seq=s, ref_seq=ref_spike, rbd_start=RBD_START, rbd_end=RBD_END,
                              extraction_mode="hybrid", suspicious_prefixes=set(DEFAULT_SUSPICIOUS_PREFIXES),
                              simple_identity_threshold=0.60, ref_flank=250, query_flank=450)
            if ext["extraction_status"] == "ok" and ext.get("mapping_complete", False):
                continue                      # the deployed loop keeps these; not our population
            n_fail += 1
            reasons[ext.get("failure_reason") or ext["extraction_status"]] += 1
            ok = ext["extraction_status"] == "ok" and ext.get("mapping_complete", False)
            if ok:
                n_ok += 1
                methods[ext["extraction_method"]] += 1
                vok, mism, n_amb = validity_bound(s, ref_spike)
                if vok:
                    n_valid += 1
                    rbd = ext["sequence"]
                    muts = {f"{r}{RBD_START + i}{b}" for i, (b, r) in enumerate(zip(rbd, ref_rbd)) if b != r}
                    novel |= (muts - have)
                    if len(examples) < 3:
                        examples.append({"accession": sid, "method": ext["extraction_method"],
                                         "resolved_mismatches": mism, "n_ambiguous": n_amb,
                                         "n_mutations": len(muts)})
        result["batches"][bdir.name] = {
            "n_extraction_failures": n_fail,
            "failure_reasons": dict(reasons),
            "recoverable": n_ok,
            "recoverable_and_valid": n_valid,
            "recovery_methods": dict(methods),
            "novel_mutations_from_recovery": sorted(novel),
            "n_novel_mutations": len(novel),
            "examples": examples,
        }
        print(f"{bdir.name}: failures={n_fail} recoverable={n_ok} recoverable_and_valid={n_valid} "
              f"novel_mutations={len(novel)}")

    tot = {k: sum(b[k] for b in result["batches"].values())
           for k in ("n_extraction_failures", "recoverable", "recoverable_and_valid")}
    allnovel = set()
    for b in result["batches"].values():
        allnovel |= set(b["novel_mutations_from_recovery"])
    result["summary"] = {**tot, "n_novel_mutations_union": len(allnovel),
                         "novel_mutations_union": sorted(allnovel),
                         "verdict": ("deviation on this gate has a measured effect"
                                     if allnovel else
                                     "deviation on this gate has NO measured effect: the deployed "
                                     "extractor's failures are not recoverable into new information")}
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result["summary"].items() if k != "novel_mutations_union"}, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
