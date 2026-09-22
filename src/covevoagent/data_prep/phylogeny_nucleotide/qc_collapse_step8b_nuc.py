#!/usr/bin/env python3
"""Step 8b-2: nucleotide QC + haplotype collapse for the extracted Step 8b subset.

Quality filters (defaults, tune via CLI):
  - length within [min_len, max_len]      (Wuhan-Hu-1 Spike gene = 3,822 nt)
  - N ratio <= max_n_ratio                (drop high-N sequences)
  - ambiguity ratio <= max_ambig_ratio    (non-ACGT characters, excluding N)

Records passing QC are collapsed on exact sequence identity into haplotypes
(abundance-descending, sha256 tie-break — same convention as Step 8). The
Wuhan-Hu-1 reference record (EPI_ISL_402124) is exempt from QC and exported as
REF_WUHAN_HU_1. Original headers are parsed for the EPI_ISL ID; all other
metadata comes from 06_tree_subset_metadata.tsv.

Outputs (in --output-dir):
  step8b_unique_haplotypes.fasta            collapsed nuc haplotypes (passing QC)
  step8b_haplotypes_with_reference.fasta    REF_WUHAN_HU_1 + haplotypes
  step8b_haplotype_summary.tsv              per-haplotype stats + dominant metadata
  step8b_sample_to_haplotype.tsv            sample -> haplotype mapping
  step8b_nuc_qc_report.json                 QC and collapse statistics
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

EPI_RE = re.compile(r"EPI_ISL_\d+")
REFERENCE_ID = "EPI_ISL_402124"
ALLOWED_NUC = set("ACGT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, help="step8b_extracted_subset.fasta")
    parser.add_argument("--metadata", required=True, help="06_tree_subset_metadata.tsv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-len", type=int, default=3600)
    parser.add_argument("--max-len", type=int, default=3950)
    parser.add_argument("--max-n-ratio", type=float, default=0.05)
    parser.add_argument("--max-ambig-ratio", type=float, default=0.05)
    return parser.parse_args()


def record_id_from_header(header: str) -> str | None:
    fields = header.split("|")
    for candidate in (fields[3] if len(fields) > 3 else "", header):
        if candidate.startswith("EPI_ISL_"):
            return candidate
    match = EPI_RE.search(header)
    return match.group(0) if match else None


def read_fasta(path: Path) -> dict[str, tuple[str, str]]:
    records: dict[str, tuple[str, str]] = {}
    header = ""
    chunks: list[str] = []

    def store() -> None:
        if not header:
            return
        record_id = record_id_from_header(header)
        if record_id is None:
            raise ValueError(f"cannot parse EPI_ISL from header: {header!r}")
        if record_id in records:
            raise ValueError(f"duplicate FASTA ID: {record_id}")
        records[record_id] = (header, "".join(chunks).upper().rstrip("*"))

    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                store()
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
        store()
    return records


def write_fasta_record(handle, record_id: str, sequence: str, width: int = 80) -> None:
    handle.write(f">{record_id}\n")
    for start in range(0, len(sequence), width):
        handle.write(sequence[start : start + width] + "\n")


def mode(values: list[str]) -> str:
    cleaned = [value for value in values if value]
    if not cleaned:
        return "unknown"
    return Counter(cleaned).most_common(1)[0][0]


def main() -> None:
    args = parse_args()
    fasta_path = Path(args.fasta)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_fasta(fasta_path)
    with Path(args.metadata).open(encoding="utf-8", errors="replace", newline="") as handle:
        metadata = {row["epi_isl_id"]: row for row in csv.DictReader(handle, delimiter="\t")}

    reference_header, reference_sequence = records.pop(REFERENCE_ID, (None, None))

    drop_reasons: Counter[str] = Counter()
    length_dist: Counter[int] = Counter()
    accepted: dict[str, tuple[str, str]] = {}
    for record_id, (header, sequence) in records.items():
        length_dist[len(sequence)] += 1
        n_count = sequence.count("N")
        n_ratio = n_count / len(sequence) if sequence else 1.0
        ambig_ratio = sum(base not in ALLOWED_NUC for base in sequence) / len(sequence) if sequence else 1.0
        if not (args.min_len <= len(sequence) <= args.max_len):
            drop_reasons["length_out_of_range"] += 1
        elif n_ratio > args.max_n_ratio:
            drop_reasons["high_n_ratio"] += 1
        elif ambig_ratio > args.max_ambig_ratio:
            drop_reasons["high_ambiguity_ratio"] += 1
        else:
            accepted[record_id] = (header, sequence)

    sequence_to_ids: dict[str, list[str]] = defaultdict(list)
    for record_id, (_, sequence) in accepted.items():
        sequence_to_ids[sequence].append(record_id)

    sorted_haplotypes = sorted(
        sequence_to_ids.items(),
        key=lambda item: (-len(item[1]), hashlib.sha256(item[0].encode()).hexdigest()),
    )
    haplotype_rows: list[dict[str, str | int | float]] = []
    mapping_rows: list[dict[str, str]] = []

    haplotype_fasta = output_dir / "step8b_unique_haplotypes.fasta"
    with haplotype_fasta.open("w", encoding="utf-8") as fasta_handle:
        for index, (sequence, sample_ids) in enumerate(sorted_haplotypes, start=1):
            haplotype_id = f"HAP_{index:06d}"
            sample_rows = [metadata[sample_id] for sample_id in sample_ids if sample_id in metadata]
            dates = sorted(row["sample_collection_date"] for row in sample_rows if row["sample_collection_date"])
            lineages = [row.get("lineage", "") for row in sample_rows]
            countries = [row.get("country", "") for row in sample_rows]
            n_count = sequence.count("N")
            write_fasta_record(fasta_handle, haplotype_id, sequence)
            haplotype_rows.append(
                {
                    "haplotype_id": haplotype_id,
                    "sample_count": len(sample_ids),
                    "sequence_length": len(sequence),
                    "n_count": n_count,
                    "n_ratio": n_count / len(sequence),
                    "ambig_count": sum(base not in ALLOWED_NUC for base in sequence) - n_count,
                    "ambig_ratio": sum(base not in ALLOWED_NUC for base in sequence) / len(sequence),
                    "first_date": dates[0] if dates else "",
                    "last_date": dates[-1] if dates else "",
                    "dominant_lineage": mode(lineages),
                    "dominant_country": mode(countries),
                    "lineage_count": len({value for value in lineages if value}),
                    "country_count": len({value for value in countries if value}),
                    "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                }
            )
            for sample_id in sorted(sample_ids):
                row = metadata.get(sample_id, {})
                mapping_rows.append(
                    {
                        "haplotype_id": haplotype_id,
                        "epi_isl_id": sample_id,
                        "sample_collection_date": row.get("sample_collection_date", ""),
                        "country": row.get("country", ""),
                        "lineage": row.get("lineage", ""),
                    }
                )

    combined_fasta = output_dir / "step8b_haplotypes_with_reference.fasta"
    with combined_fasta.open("w", encoding="utf-8") as output_handle:
        if reference_sequence is None:
            raise ValueError(f"reference {REFERENCE_ID} not found in {fasta_path}")
        write_fasta_record(output_handle, "REF_WUHAN_HU_1", reference_sequence)
        with haplotype_fasta.open(encoding="utf-8") as input_handle:
            for line in input_handle:
                output_handle.write(line)

    def write_tsv(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    write_tsv(output_dir / "step8b_haplotype_summary.tsv", haplotype_rows)
    write_tsv(output_dir / "step8b_sample_to_haplotype.tsv", mapping_rows)

    haplotype_sizes = Counter(len(ids) for ids in sequence_to_ids.values())
    report = {
        "inputs": {"fasta": str(fasta_path), "metadata": str(Path(args.metadata))},
        "qc": {
            "sample_count": len(records),
            "min_len": args.min_len,
            "max_len": args.max_len,
            "max_n_ratio": args.max_n_ratio,
            "max_ambig_ratio": args.max_ambig_ratio,
            "accepted_count": len(accepted),
            "drop_reasons": dict(drop_reasons),
            "length_distribution": dict(sorted(length_dist.items())),
            "min_length": min(length_dist) if length_dist else None,
            "max_length": max(length_dist) if length_dist else None,
            "metadata_lookup_miss_count": len([i for i in accepted if i not in metadata]),
        },
        "haplotype_qc": {
            "unique_haplotype_count": len(sequence_to_ids),
            "collapsed_duplicate_sample_count": len(accepted) - len(sequence_to_ids),
            "largest_haplotype_sample_count": max(haplotype_sizes) if haplotype_sizes else 0,
            "haplotype_size_distribution": dict(sorted(haplotype_sizes.items())),
        },
        "reference": {
            "source_id": REFERENCE_ID,
            "output_id": "REF_WUHAN_HU_1",
            "source_header": reference_header,
            "length": len(reference_sequence) if reference_sequence else None,
            "in_metadata": REFERENCE_ID in metadata,
        },
        "outputs": {
            "haplotype_fasta": str(haplotype_fasta),
            "combined_fasta": str(combined_fasta),
            "haplotype_summary": str(output_dir / "step8b_haplotype_summary.tsv"),
            "sample_to_haplotype": str(output_dir / "step8b_sample_to_haplotype.tsv"),
        },
    }
    report_path = output_dir / "step8b_nuc_qc_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
