#!/usr/bin/env python3
"""Step 8b-4: recombination screening with 3SEQ on a representative downsample.

3SEQ's exhaustive triplet scan is intractable on 12-15k haplotypes, so the scan
runs on a per-lineage representative subset: the most abundant haplotype per
lineage, capped at --max-seqs (Wuhan reference always included). Lineages whose
representative appears as the *child* in a significant triplet are flagged as
putatively recombinant (the plan's intent: tag and analyze separately).

3SEQ writes `3s.rec.csv` / `3s.summary.csv` into its working directory; both are
kept in --work-dir and parsed into the report.

Outputs:
  step8b_recomb_input.fasta          representative subset fed to 3SEQ
  step8b_recomb_triplets.tsv         significant recombinant triplets
  step8b_recomb_lineages.tsv         flagged recombinant lineages
  step8b_recombination_report.json   scan statistics
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--haplotype-summary", required=True, help="step8b_haplotype_summary.tsv")
    parser.add_argument(
        "--alignment",
        required=True,
        help="step8b_aligned_trimmed.fasta (aligned, equal-length — 3SEQ requires an alignment)",
    )
    parser.add_argument("--work-dir", required=True, help="directory for 3SEQ run + outputs")
    parser.add_argument("--max-seqs", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.05, help="3SEQ -t rejection threshold")
    return parser.parse_args()


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_fasta(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    header = ""
    chunks: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header:
                    records[header] = "".join(chunks)
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if header:
            records[header] = "".join(chunks)
    return records


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    summary = read_summary(Path(args.haplotype_summary))
    by_lineage: dict[str, list[dict[str, str]]] = {}
    for row in summary:
        by_lineage.setdefault(row["dominant_lineage"] or "unknown", []).append(row)
    lineages_by_abundance = sorted(
        by_lineage.items(),
        key=lambda item: (-sum(int(r["sample_count"]) for r in item[1]), item[0]),
    )

    representatives: list[str] = []
    for lineage, rows in lineages_by_abundance:
        if len(representatives) >= args.max_seqs:
            break
        top = max(rows, key=lambda r: int(r["sample_count"]))
        representatives.append(top["haplotype_id"])

    fasta = read_fasta(Path(args.alignment))
    if "REF_WUHAN_HU_1" not in fasta:
        raise ValueError("REF_WUHAN_HU_1 missing from alignment")
    missing = [name for name in representatives if name not in fasta]
    if missing:
        raise ValueError(f"representatives missing from alignment: {missing[:5]}")

    input_fasta = work_dir / "step8b_recomb_input.fasta"
    with input_fasta.open("w", encoding="utf-8") as out:
        for name in ["REF_WUHAN_HU_1", *representatives]:
            seq = fasta[name]
            out.write(f">{name}\n")
            for start in range(0, len(seq), 80):
                out.write(seq[start : start + 80] + "\n")

    cmd = ["3seq", "-single", str(input_fasta), "-t" + str(args.threshold)]
    result = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)

    # 3SEQ writes 3s.rec.csv only when significant triplets exist; 3s.log
    # always exists. The scan statistics come from the console output.
    log_text = (work_dir / "3s.log").read_text(encoding="utf-8", errors="replace") if (work_dir / "3s.log").exists() else result.stdout
    triples_match = re.search(r"Number of triples tested\s*:\s*([\d.eE+-]+)", log_text)
    uncorrected_match = re.search(r"Uncorrected p\s*=\s*([\d.eE+-]+)", log_text)
    bonferroni_match = re.search(r"Bonferroni\s+p\s*=\s*([\d.eE+-]+)", log_text)
    if triples_match is None:
        raise RuntimeError(
            "3seq output does not contain scan statistics — likely a usage error:\n"
            f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-2000:]}"
        )
    triplets_tested = triples_match.group(1)
    best_uncorrected_p = uncorrected_match.group(1) if uncorrected_match else None
    best_bonferroni_p = bonferroni_match.group(1) if bonferroni_match else None

    rec_path = work_dir / "3s.rec.csv"
    triplets: list[dict[str, str]] = []
    if rec_path.exists():
        with rec_path.open(encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                triplets.append(row)

    child_lineages: set[str] = set()
    by_id = {row["haplotype_id"]: row for row in summary}
    for triplet in triplets:
        child = triplet.get("child") or triplet.get("seq1") or ""
        if child in by_id:
            child_lineages.add(by_id[child]["dominant_lineage"] or "unknown")
        elif child == "REF_WUHAN_HU_1":
            child_lineages.add("REFERENCE")

    triplets_path = work_dir / "step8b_recomb_triplets.tsv"
    with triplets_path.open("w", encoding="utf-8", newline="") as out:
        if triplets:
            writer = csv.DictWriter(out, fieldnames=list(triplets[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(triplets)

    lineages_path = work_dir / "step8b_recomb_lineages.tsv"
    with lineages_path.open("w", encoding="utf-8") as out:
        out.write("lineage\n")
        for lineage in sorted(child_lineages):
            out.write(f"{lineage}\n")

    report = {
        "inputs": {"haplotype_summary": str(Path(args.haplotype_summary)), "alignment": str(Path(args.alignment))},
        "scan": {
            "max_seqs": args.max_seqs,
            "threshold": args.threshold,
            "representative_count": len(representatives),
            "representative_lineage_count": len(representatives),
            "input_fasta": str(input_fasta),
            "3seq_command": " ".join(cmd),
            "3seq_exit_code": result.returncode,
        },
        "results": {
            "significant_triplet_count": len(triplets),
            "triplets_tested": triplets_tested,
            "best_uncorrected_p": best_uncorrected_p,
            "best_bonferroni_p": best_bonferroni_p,
            "triplets_file": str(triplets_path),
            "flagged_recombinant_lineage_count": len(child_lineages),
            "flagged_recombinant_lineages": sorted(child_lineages),
            "lineages_file": str(lineages_path),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    report_path = work_dir / "step8b_recombination_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
