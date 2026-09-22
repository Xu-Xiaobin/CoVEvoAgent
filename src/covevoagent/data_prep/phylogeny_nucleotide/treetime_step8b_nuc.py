#!/usr/bin/env python3
"""Step 8b-6: time-calibrated tree with TreeTime on a downsampled tip subset.

Downsamples the IQ-TREE2 tree to one haplotype per lineage-month (most
abundant per stratum), capped at --max-tips (Wuhan reference always kept),
roots the tree at REF_WUHAN_HU_1, and runs TreeTime (clock-rate optimization,
--keep-root). Branch lengths from the ML tree are in subs/site, so the clock
rate is estimated per year.

Outputs:
  step8b_treetime_input.nwk           rooted, downsampled input tree
  step8b_treetime_dates.csv           tip -> first collection date (csv — treetime
                                      picks the delimiter by extension)
  step8b_treetime_aln.fasta           downsampled alignment
  treetime_out/                       TreeTime outputs (timetree.nwk, log.txt)
  step8b_treetime_report.json         clock rate, R^2, tip/date statistics
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from Bio import Phylo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, help="IQ-TREE2 .treefile")
    parser.add_argument("--haplotype-summary", required=True, help="step8b_haplotype_summary.tsv")
    parser.add_argument("--alignment", required=True, help="step8b_aligned_trimmed.fasta")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--max-tips", type=int, default=2000)
    parser.add_argument("--ref-date", default="2019-12-30")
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
    dated = [row for row in summary if row.get("first_date")]
    strata: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in dated:
        strata[(row["dominant_lineage"] or "unknown", row["first_date"][:7])].append(row)

    keep: list[str] = ["REF_WUHAN_HU_1"]
    for key in sorted(strata, key=lambda k: (-sum(int(r["sample_count"]) for r in strata[k]), k)):
        if len(keep) >= args.max_tips:
            break
        keep.append(max(strata[key], key=lambda r: int(r["sample_count"]))["haplotype_id"])

    keep_set = set(keep)
    tree = Phylo.read(Path(args.tree), "newick")
    tree.root_with_outgroup(tree.find_any(name="REF_WUHAN_HU_1"))
    for tip in list(tree.get_terminals()):
        if tip.name not in keep_set:
            tree.prune(tip)

    input_tree = work_dir / "step8b_treetime_input.nwk"
    Phylo.write(tree, input_tree, "newick")

    dates_path = work_dir / "step8b_treetime_dates.csv"
    by_id = {row["haplotype_id"]: row for row in summary}
    with dates_path.open("w", encoding="utf-8") as out:
        out.write("name,date\n")
        for name in keep:
            if name == "REF_WUHAN_HU_1":
                out.write(f"{name},{args.ref_date}\n")
            else:
                out.write(f"{name},{by_id[name]['first_date']}\n")

    alignment = read_fasta(Path(args.alignment))
    aln_path = work_dir / "step8b_treetime_aln.fasta"
    with aln_path.open("w", encoding="utf-8") as out:
        for name in keep:
            seq = alignment.get(name)
            if seq is None:
                raise ValueError(f"tip {name} missing from alignment")
            out.write(f">{name}\n")
            for start in range(0, len(seq), 80):
                out.write(seq[start : start + 80] + "\n")

    tt_out = work_dir / "treetime_out"
    cmd = [
        "treetime",
        "--tree", str(input_tree),
        "--dates", str(dates_path),
        "--aln", str(aln_path),
        "--keep-root",
        "--outdir", str(tt_out),
        "--verbose", "2",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"treetime failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")

    clock_path = tt_out / "molecular_clock.txt"
    clock_text = clock_path.read_text(encoding="utf-8", errors="replace") if clock_path.exists() else ""
    rate_match = re.search(r"--rate:\s*([\d.eE+-]+)", clock_text)
    r2_match = re.search(r"--r\^?2:\s*([\d.eE+-]+)", clock_text, re.IGNORECASE)

    report = {
        "inputs": {
            "tree": str(Path(args.tree)),
            "haplotype_summary": str(Path(args.haplotype_summary)),
        },
        "downsample": {
            "max_tips": args.max_tips,
            "tip_count": len(keep),
            "lineage_month_strata": len(strata),
            "dates_file": str(dates_path),
            "alignment_file": str(aln_path),
            "input_tree": str(input_tree),
        },
        "treetime": {
            "command": " ".join(cmd),
            "exit_code": result.returncode,
            "clock_rate_per_year": float(rate_match.group(1)) if rate_match else None,
            "root_to_tip_r2": float(r2_match.group(1)) if r2_match else None,
            "timetree_nwk": str(tt_out / "timetree.nwk"),
            "outdir": str(tt_out),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    report_path = work_dir / "step8b_treetime_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
