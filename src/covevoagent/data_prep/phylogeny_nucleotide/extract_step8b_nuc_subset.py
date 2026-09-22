#!/usr/bin/env python3
"""Step 8b-1: extract the 20,000-sample Step 8 subset from the ~69 GB Spike nucleotide FASTA.

Streams the large FASTA (never loads it fully), keeps records whose EPI_ISL ID
is in the tree-subset metadata, and always includes the Wuhan-Hu-1 reference
(EPI_ISL_402124) when present in the source. Original headers are preserved so
no information is lost for downstream annotation.

Outputs (in --output-dir):
  step8b_extracted_subset.fasta       matching records, original headers
  step8b_extraction_missing_ids.tsv   wanted IDs not found in the source FASTA
  step8b_extraction_report.json       matched / missing / duplicate statistics
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

EPI_RE = re.compile(r"EPI_ISL_\d+")
REFERENCE_ID = "EPI_ISL_402124"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, help="69 GB Spike nucleotide FASTA")
    parser.add_argument(
        "--metadata",
        required=True,
        help="06_tree_subset_metadata.tsv (first column = epi_isl_id)",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--max-records",
        type=int,
        default=0,
        help="stop after keeping N records (0 = keep all); used for smoke tests",
    )
    return parser.parse_args()


def read_metadata_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        header = handle.readline()
        if "epi_isl_id" not in header.lower():
            raise ValueError(f"unexpected metadata header: {header!r}")
        for line in handle:
            cols = line.rstrip("\n").split("\t")
            if cols and cols[0].startswith("EPI_ISL_"):
                ids.add(cols[0])
    return ids


def record_id_from_header(header: str) -> str | None:
    """Header format: >Spike|isolate|date|EPI_ISL_xxx|... -> field 4, else regex."""
    fields = header.split("|")
    for candidate in (fields[3] if len(fields) > 3 else "", header):
        if candidate.startswith("EPI_ISL_"):
            return candidate
    match = EPI_RE.search(header)
    return match.group(0) if match else None


def main() -> None:
    args = parse_args()
    fasta_path = Path(args.fasta)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    wanted = read_metadata_ids(Path(args.metadata))
    metadata_count = len(wanted)
    wanted.add(REFERENCE_ID)

    kept: dict[str, tuple[str, str]] = {}  # record_id -> (header, sequence)
    scanned = 0
    duplicate_skipped = 0
    current_id: str | None = None
    current_header = ""
    current_chunks: list[str] = []

    def store() -> None:
        nonlocal duplicate_skipped
        if current_id is None or current_id not in wanted:
            return
        if current_id in kept:
            duplicate_skipped += 1
            return
        kept[current_id] = (current_header, "".join(current_chunks))

    out_path = output_dir / "step8b_extracted_subset.fasta"
    with fasta_path.open(encoding="utf-8", errors="replace") as handle, \
            out_path.open("w", encoding="utf-8") as out:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                store()
                if args.max_records and len(kept) >= args.max_records:
                    break
                current_header = line[1:]
                current_id = record_id_from_header(current_header)
                current_chunks = []
                if current_id is not None:
                    scanned += 1
            elif current_id is not None and current_id in wanted:
                current_chunks.append(line)
        store()

        for header, sequence in kept.values():
            out.write(f">{header}\n")
            for start in range(0, len(sequence), 80):
                out.write(sequence[start : start + 80] + "\n")

    missing = sorted(wanted - kept.keys())
    missing_path = output_dir / "step8b_extraction_missing_ids.tsv"
    with missing_path.open("w", encoding="utf-8") as handle:
        handle.write("epi_isl_id\n")
        for record_id in missing:
            handle.write(f"{record_id}\n")

    report = {
        "inputs": {"fasta": str(fasta_path), "metadata": str(Path(args.metadata))},
        "extraction": {
            "metadata_count": metadata_count,
            "reference_id": REFERENCE_ID,
            "reference_present_in_source": REFERENCE_ID in kept,
            "scanned_records": scanned,
            "kept_records": len(kept),
            "duplicate_records_skipped": duplicate_skipped,
            "missing_id_count": len(missing),
            "missing_ids_file": str(missing_path),
            "output_fasta": str(out_path),
            "output_bytes": out_path.stat().st_size,
            "elapsed_seconds": round(time.time() - t0, 1),
        },
    }
    report_path = output_dir / "step8b_extraction_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
