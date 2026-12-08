#!/usr/bin/env python3
"""Step 8b-5b: QC the Step 8b nucleotide tree (tips, support, temporal signal).

Parses the IQ-TREE2 Newick (SH-aLRT/UFBoot pair support), reports the support
distribution, and computes root-to-tip vs collection-date regression using the
haplotype summary dates (reference tip = 2019-12-30).

Outputs: step8b_tree_analysis_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from Bio import Phylo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, help="IQ-TREE2 .treefile")
    parser.add_argument("--haplotype-summary", required=True, help="step8b_haplotype_summary.tsv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ref-date", default="2019-12-30")
    return parser.parse_args()


def read_haplotype_dates(path: Path) -> dict[str, str]:
    dates: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        id_col = header.index("haplotype_id")
        first_col = header.index("first_date")
        for line in handle:
            cols = line.rstrip("\n").split("\t")
            if cols[first_col]:
                dates[cols[id_col]] = cols[first_col]
    return dates


def main() -> None:
    args = parse_args()
    tree_path = Path(args.tree)
    tree = Phylo.read(tree_path, "newick")

    tips = [tip.name for tip in tree.get_terminals()]
    tip_names = {name for name in tips if name}
    internal_nodes = tree.get_nonterminals()

    # SH-aLRT / UFBoot pairs from the Newick string (IQ-TREE2 .treefile format).
    text = tree_path.read_text(encoding="utf-8")
    pairs = [(float(a), float(b)) for a, b in re.findall(r"\)(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", text)]
    sh_alrt = [p[0] for p in pairs]
    ufboot = [p[1] for p in pairs]

    # Root-to-tip distances vs first collection date.
    dates = read_haplotype_dates(Path(args.haplotype_summary))
    dates["REF_WUHAN_HU_1"] = args.ref_date
    from datetime import date

    def to_days(value: str) -> float:
        return date.fromisoformat(value).toordinal()

    rooted = tree.rooted if hasattr(tree, "rooted") else True
    rtt_rows: list[dict[str, str | float]] = []
    for tip in tips:
        if not tip:
            continue
        if tip in dates:
            dist = tree.distance(tip, tree.root)
            rtt_rows.append({"tip": tip, "distance": dist, "date": dates[tip], "date_ordinal": to_days(dates[tip])})

    temporal: dict[str, float | str] = {}
    if len(rtt_rows) > 10:
        xs = [row["date_ordinal"] for row in rtt_rows]
        ys = [row["distance"] for row in rtt_rows]
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        var_x = sum((x - mean_x) ** 2 for x in xs)
        var_y = sum((y - mean_y) ** 2 for y in ys)
        slope = cov / var_x if var_x else 0.0
        pearson = cov / (var_x * var_y) ** 0.5 if var_x and var_y else 0.0
        temporal = {
            "pearson_r": round(pearson, 6),
            "linear_slope_substitutions_per_site_per_year": round(slope * 365.25, 6),
            "tip_count_with_dates": n,
            "rtt_rows": rtt_rows,
        }

    report = {
        "inputs": {"tree": str(tree_path), "haplotype_summary": str(Path(args.haplotype_summary))},
        "tree": {
            "terminal_count": len(tips),
            "named_tip_count": len(tip_names),
            "internal_node_count": len(internal_nodes),
            "is_rooted": rooted,
            "support_pair_count": len(pairs),
            "sh_alrt_median": round(statistics.median(sh_alrt), 3) if sh_alrt else None,
            "sh_alrt_ge_80_fraction": round(sum(x >= 80 for x in sh_alrt) / len(sh_alrt), 4) if sh_alrt else None,
            "ufboot_median": round(statistics.median(ufboot), 3) if ufboot else None,
            "ufboot_ge_80_fraction": round(sum(x >= 80 for x in ufboot) / len(ufboot), 4) if ufboot else None,
            "ufboot_ge_95_fraction": round(sum(x >= 95 for x in ufboot) / len(ufboot), 4) if ufboot else None,
        },
        "temporal_signal": temporal,
    }
    report_path = Path(args.output_dir) / "step8b_tree_analysis_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
