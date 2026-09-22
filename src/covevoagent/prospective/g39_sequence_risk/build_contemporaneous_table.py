#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G39 leg 1, step 1 — the haplotype x month table for the contemporaneous era.

G26 built this table for the 2019-2025 protein dump (53,031 haplotypes x 78 months). It has no
2025-2026 era: the dump ends 2025-07 and a pre-window is required before any origin, so the
contemporaneous universe could not be evaluated at sequence level at all. This builds the missing
half from the Nextclade **S translation** of the full 2024-09 -> 2026-09 export, using the **same
recipe G26 used** on the protein dump so the two tables are comparable:

  * positions: the RBD window is the pipeline's 319-541 on the 1,274-aa Wuhan spike, compared to the
    same reference the deployed loop uses (`output/surveillance_loop/reference_spike.fasta`);
  * validity bound: total length 1250-1290 aa (G26 bug #1: unvalidated slicing admitted frame-shifted
    records, and those artefacts had the *highest* fate values) and <= 40 RBD differences;
  * ambiguity handled exactly as the deployed pipeline does it: `X` on either side is an *ambiguous*
    position, not a substitution (`g16_surveillance_loop.py::enumerate_mutations`), so it is not
    counted as a difference; and the deployed QC gate `X_MAX = 0.10` applies, because a stretch of
    unsequenced residues must not become an artificial haplotype;
  * haplotype identity: the RBD sequence string, exactly as in G26.

The table is an input, not a result: no outcome is computed here.

Usage:  python build_contemporaneous_table.py [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import re
import time
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
S_FASTA = paths.output_dir() / "prospective/prospective_leg/full_export/data/nextclade_out/nextclade.cds_translation.S.fasta"
REF_FASTA = paths.output_dir() / "surveillance_loop/reference_spike.fasta"
OUT = HERE / "contemporaneous_haplotype_month_counts.pkl"

RBD_START, RBD_END = 319, 541          # 1-based inclusive, as in the pipeline
MIN_LEN, MAX_LEN = 1250, 1290
MAX_RBD_MUT = 40
X_MAX = 0.10                            # the deployed QC gate (g16_surveillance_loop.py)
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")
HEADER_DATE = re.compile(r"\|(\d{4}-\d{2})(?:-\d{2})?\|?$")


def load_reference() -> str:
    with open(REF_FASTA) as fh:
        fh.readline()
        return "".join(ln.strip() for ln in fh if not ln.startswith(">"))


def parse_header(header: str):
    """'>EPI_ISL_x|strain|2025-07-15' -> ('EPI_ISL_x', '2025-07')."""
    parts = header.lstrip(">").split("|")
    sid = next((p for p in parts if p.startswith("EPI_ISL_")), None)
    month = None
    for p in reversed(parts):
        m = re.match(r"^(\d{4})-(\d{2})(?:-(\d{2}))?$", p.strip())
        if m:
            month = f"{m.group(1)}-{m.group(2)}"
            break
    return sid, month


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ref = load_reference()
    ref_rbd = ref[RBD_START - 1:RBD_END]
    assert len(ref) == 1274 and len(ref_rbd) == 223, (len(ref), len(ref_rbd))

    counts: dict[str, dict[str, int]] = {}
    totals: collections.Counter = collections.Counter()
    dropped = collections.Counter()
    n = 0
    t0 = time.time()
    with open(S_FASTA) as fh:
        header, seq_parts = None, []
        for line in fh:
            if line.startswith(">"):
                if header is not None:
                    n += 1
                    _consume(header, "".join(seq_parts), ref, ref_rbd, counts, totals, dropped)
                header, seq_parts = line.strip(), []
                if args.limit and n >= args.limit:
                    break
            else:
                seq_parts.append(line.strip())
        else:
            if header is not None:
                n += 1
                _consume(header, "".join(seq_parts), ref, ref_rbd, counts, totals, dropped)

    blob = {"counts": counts, "totals": dict(totals)}
    with open(OUT, "wb") as fh:
        pickle.dump(blob, fh)
    months = sorted(totals)
    summary = {
        "source": str(S_FASTA.relative_to(REPO)),
        "s_source_sha256": hashlib.sha256(S_FASTA.read_bytes()).hexdigest() if S_FASTA.stat().st_size < 10**9 else "skipped-large",
        "n_records_read": n,
        "n_haplotypes": len(counts),
        "months": {"first": months[0] if months else None, "last": months[-1] if months else None,
                   "n": len(months)},
        "dropped": dict(dropped),
        "elapsed_s": round(time.time() - t0, 1),
        "recipe": {"rbd_window_1based": [RBD_START, RBD_END], "length_window": [MIN_LEN, MAX_LEN],
                   "max_rbd_differences": MAX_RBD_MUT, "x_max": X_MAX,
                   "ambiguity": "X is ambiguous, not a substitution (deployed enumerate_mutations)",
                   "divergence_denominator": "223 RBD positions (the deployed window)",
                   "identity": "RBD amino-acid string (as in G26)",
                   "note": "input table only; no outcome computed here"},
    }
    (HERE / "contemporaneous_table_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def _consume(header, seq, ref, ref_rbd, counts, totals, dropped):
    sid, month = parse_header(header)
    if not month or not sid:
        dropped["header_unparseable"] += 1
        return
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        dropped["length_out_of_window"] += 1
        return
    rbd = seq[RBD_START - 1:RBD_END]
    if len(rbd) != len(ref_rbd):
        dropped["rbd_window_short"] += 1
        return
    # ambiguity first, then divergence — the deployed order and the deployed denominator
    n_x = sum(1 for c in rbd if c not in STD_AA)
    if n_x / len(rbd) > X_MAX:
        dropped["high_ambiguity"] += 1
        return
    diffs = sum(1 for a, b in zip(rbd, ref_rbd) if a != b and a in STD_AA and b in STD_AA)
    if diffs > MAX_RBD_MUT:
        dropped["too_divergent"] += 1
        return
    counts.setdefault(rbd, {})
    counts[rbd][month] = counts[rbd].get(month, 0) + 1
    totals[month] += 1


if __name__ == "__main__":
    main()
