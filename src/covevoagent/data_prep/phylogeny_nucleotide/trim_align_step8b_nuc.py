#!/usr/bin/env python3
"""Step 8b-3b: trim + filter a Nextclade-aligned Spike nucleotide alignment.

Nextclade aligns partial (Spike-only) sequences against the full-genome
reference, so the alignment contains ~26 kb of leading/trailing gap columns.
This script crops the alignment to the reference Spike region
(21563-25384 in MN908947), then drops columns within the region that are
gap-rich or ambiguity-rich. Insertion columns (reference-gap columns) are
dropped; deletions (common in Spike) are retained.

The coordinate walker is the reference row (MN908947) when present, else the
REF_WUHAN_HU_1 query row (identical in the Spike region).

Outputs (in --output-dir):
  step8b_aligned_trimmed.fasta     final alignment for tree inference
  step8b_trim_report.json          column statistics before/after
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ALLOWED_NUC = set("ACGT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", required=True, help="nextclade aligned fasta")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ref-spike-start", type=int, default=21563)
    parser.add_argument("--ref-spike-end", type=int, default=25384)
    parser.add_argument("--max-gap-ratio", type=float, default=0.5)
    parser.add_argument("--max-ambig-ratio", type=float, default=0.5)
    return parser.parse_args()


def read_alignment(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header = ""
    chunks: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header:
                    records.append((header, "".join(chunks)))
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
        if header:
            records.append((header, "".join(chunks)))
    return records


def main() -> None:
    args = parse_args()
    records = read_alignment(Path(args.alignment))
    if not records:
        raise ValueError("empty alignment")
    n_cols = len(records[0][1])
    if any(len(seq) != n_cols for _, seq in records):
        raise ValueError("ragged alignment")

    walker_name = next((name for name, _ in records if name == "MN908947"), None)
    if walker_name is None:
        walker_name = next((name for name, _ in records if name == "REF_WUHAN_HU_1"), None)
    if walker_name is None:
        raise ValueError("neither MN908947 nor REF_WUHAN_HU_1 found in alignment")
    walker = next(seq for name, seq in records if name == walker_name)
    if "-" in walker.rstrip("-").lstrip("-"):
        raise ValueError("coordinate walker has internal gaps; cannot map reference positions")

    # Column -> reference genome position (1-based), only where walker has a base.
    # A full-genome walker (MN908947) starts at genome position 1; a Spike-only
    # walker (REF_WUHAN_HU_1) starts at the Spike region start in the genome.
    ref_pos_by_col: dict[int, int] = {}
    genome_pos = 0 if walker_name == "MN908947" else args.ref_spike_start - 1
    for col in range(n_cols):
        if walker[col] == "-":
            continue
        genome_pos += 1
        ref_pos_by_col[col] = genome_pos

    def col_is_gap_or_ambig(col: int) -> bool:
        bases = [seq[col] for _, seq in records]
        total = len(bases)
        gaps = sum(base == "-" for base in bases)
        ambiguous = sum(base not in ALLOWED_NUC for base in bases)
        return gaps / total > args.max_gap_ratio or ambiguous / total > args.max_ambig_ratio

    kept_columns: list[int] = []
    dropped_in_region = 0
    for col in range(n_cols):
        ref_pos = ref_pos_by_col.get(col, 0)
        if not (args.ref_spike_start <= ref_pos <= args.ref_spike_end):
            continue
        if col_is_gap_or_ambig(col):
            dropped_in_region += 1
            continue
        kept_columns.append(col)

    out_path = Path(args.output_dir) / "step8b_aligned_trimmed.fasta"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for name, seq in records:
            trimmed = "".join(seq[col] for col in kept_columns)
            out.write(f">{name}\n")
            for start in range(0, len(trimmed), 80):
                out.write(trimmed[start : start + 80] + "\n")

    report = {
        "inputs": {"alignment": str(Path(args.alignment))},
        "filter": {
            "ref_spike_start": args.ref_spike_start,
            "ref_spike_end": args.ref_spike_end,
            "max_gap_ratio": args.max_gap_ratio,
            "max_ambig_ratio": args.max_ambig_ratio,
            "coordinate_walker": walker_name,
        },
        "alignment": {
            "sequence_count": len(records),
            "columns_before_crop": n_cols,
            "spike_region_columns": sum(
                1 for pos in ref_pos_by_col.values() if args.ref_spike_start <= pos <= args.ref_spike_end
            ),
            "columns_kept": len(kept_columns),
            "columns_dropped_in_spike_region": dropped_in_region,
            "sequence_length_after": len(kept_columns),
        },
        "outputs": {"aligned_trimmed_fasta": str(out_path)},
    }
    report_path = Path(args.output_dir) / "step8b_trim_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
