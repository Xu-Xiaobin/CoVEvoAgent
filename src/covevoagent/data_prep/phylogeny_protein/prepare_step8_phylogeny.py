#!/usr/bin/env python3
"""Prepare the Step 8 Spike subset for protein phylogeny inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


EPI_RE = re.compile(r"EPI_ISL_\d+")
ALLOWED_AA = set("ACDEFGHIKLMNPQRSTVWYX")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--reference-fasta", required=True)
    parser.add_argument("--reference-id", default="EPI_ISL_402124")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def read_fasta(path: Path) -> dict[str, tuple[str, str]]:
    records: dict[str, tuple[str, str]] = {}
    header = ""
    chunks: list[str] = []

    def store() -> None:
        if not header:
            return
        match = EPI_RE.search(header)
        sequence_id = match.group(0) if match else header.split()[0]
        if sequence_id in records:
            raise ValueError(f"Duplicate FASTA ID: {sequence_id}")
        records[sequence_id] = (header, "".join(chunks).upper().rstrip("*"))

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


def read_reference(path: Path, reference_id: str) -> tuple[str, str]:
    header = ""
    chunks: list[str] = []
    found = False
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if found:
                    break
                header = line[1:]
                found = reference_id in header
                chunks = []
            elif found:
                chunks.append(line)
    if not found:
        raise ValueError(f"Reference ID {reference_id} was not found in {path}")
    return header, "".join(chunks).upper().rstrip("*")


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
    metadata_path = Path(args.metadata)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_fasta(fasta_path)
    with metadata_path.open(encoding="utf-8", errors="replace", newline="") as handle:
        metadata = list(csv.DictReader(handle, delimiter="\t"))
    metadata_by_id = {row["epi_isl_id"]: row for row in metadata}

    fasta_ids = set(records)
    metadata_ids = set(metadata_by_id)
    if fasta_ids != metadata_ids:
        raise ValueError(
            f"FASTA/metadata mismatch: missing_fasta={len(metadata_ids - fasta_ids)}, "
            f"missing_metadata={len(fasta_ids - metadata_ids)}"
        )

    bad_sequences = {
        sequence_id: sorted(set(sequence) - ALLOWED_AA)
        for sequence_id, (_, sequence) in records.items()
        if set(sequence) - ALLOWED_AA
    }
    if bad_sequences:
        raise ValueError(f"Illegal amino-acid characters detected: {list(bad_sequences.items())[:5]}")

    sequence_to_ids: dict[str, list[str]] = defaultdict(list)
    for sequence_id, (_, sequence) in records.items():
        sequence_to_ids[sequence].append(sequence_id)

    sorted_haplotypes = sorted(
        sequence_to_ids.items(),
        key=lambda item: (-len(item[1]), hashlib.sha256(item[0].encode()).hexdigest()),
    )
    haplotype_rows: list[dict[str, str | int | float]] = []
    mapping_rows: list[dict[str, str]] = []

    haplotype_fasta = output_dir / "step8_unique_haplotypes.fasta"
    with haplotype_fasta.open("w", encoding="utf-8") as fasta_handle:
        for index, (sequence, sample_ids) in enumerate(sorted_haplotypes, start=1):
            haplotype_id = f"HAP_{index:06d}"
            sample_rows = [metadata_by_id[sample_id] for sample_id in sample_ids]
            dates = sorted(row["sample_collection_date"] for row in sample_rows if row["sample_collection_date"])
            lineages = [row.get("lineage", "") for row in sample_rows]
            countries = [row.get("country", "") for row in sample_rows]
            write_fasta_record(fasta_handle, haplotype_id, sequence)
            haplotype_rows.append(
                {
                    "haplotype_id": haplotype_id,
                    "sample_count": len(sample_ids),
                    "sequence_length": len(sequence),
                    "x_count": sequence.count("X"),
                    "x_ratio": sequence.count("X") / len(sequence),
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
                row = metadata_by_id[sample_id]
                mapping_rows.append(
                    {
                        "haplotype_id": haplotype_id,
                        "epi_isl_id": sample_id,
                        "sample_collection_date": row.get("sample_collection_date", ""),
                        "country": row.get("country", ""),
                        "lineage": row.get("lineage", ""),
                    }
                )

    reference_header, reference_sequence = read_reference(Path(args.reference_fasta), args.reference_id)
    if set(reference_sequence) - ALLOWED_AA:
        raise ValueError("Reference sequence contains illegal amino-acid characters")

    combined_fasta = output_dir / "step8_haplotypes_with_reference.fasta"
    with combined_fasta.open("w", encoding="utf-8") as output_handle:
        write_fasta_record(output_handle, "REF_WUHAN_HU_1", reference_sequence)
        with haplotype_fasta.open(encoding="utf-8") as input_handle:
            for line in input_handle:
                output_handle.write(line)

    def write_tsv(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)

    write_tsv(output_dir / "step8_haplotype_summary.tsv", haplotype_rows)
    write_tsv(output_dir / "step8_sample_to_haplotype.tsv", mapping_rows)

    lengths = Counter(len(sequence) for _, sequence in records.values())
    haplotype_sizes = Counter(len(sample_ids) for sample_ids in sequence_to_ids.values())
    report = {
        "inputs": {
            "fasta": str(fasta_path),
            "metadata": str(metadata_path),
            "reference_fasta": str(args.reference_fasta),
            "reference_id": args.reference_id,
        },
        "sample_qc": {
            "sample_count": len(records),
            "metadata_count": len(metadata),
            "length_distribution": dict(sorted(lengths.items())),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "sequence_with_x_count": sum("X" in sequence for _, sequence in records.values()),
            "total_x_count": sum(sequence.count("X") for _, sequence in records.values()),
            "illegal_sequence_count": len(bad_sequences),
            "date_min": min(row["sample_collection_date"] for row in metadata),
            "date_max": max(row["sample_collection_date"] for row in metadata),
            "lineage_count": len({row["lineage"] for row in metadata}),
            "country_count": len({row["country"] for row in metadata}),
        },
        "haplotype_qc": {
            "unique_haplotype_count": len(sequence_to_ids),
            "collapsed_duplicate_sample_count": len(records) - len(sequence_to_ids),
            "largest_haplotype_sample_count": max(len(ids) for ids in sequence_to_ids.values()),
            "haplotype_size_distribution": dict(sorted(haplotype_sizes.items())),
        },
        "reference": {
            "output_id": "REF_WUHAN_HU_1",
            "source_header": reference_header,
            "length": len(reference_sequence),
            "sha256": hashlib.sha256(reference_sequence.encode()).hexdigest(),
        },
        "outputs": {
            "haplotype_fasta": str(haplotype_fasta),
            "haplotypes_with_reference_fasta": str(combined_fasta),
            "haplotype_summary": str(output_dir / "step8_haplotype_summary.tsv"),
            "sample_to_haplotype": str(output_dir / "step8_sample_to_haplotype.tsv"),
        },
    }
    with (output_dir / "step8_preparation_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(json.dumps(report["sample_qc"], ensure_ascii=False, indent=2))
    print(json.dumps(report["haplotype_qc"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
