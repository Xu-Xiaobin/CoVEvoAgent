#!/usr/bin/env python3
"""Step 8b-7: annotate and visualize the Step 8b nucleotide tree.

Roots the IQ-TREE2 tree at REF_WUHAN_HU_1, joins haplotype metadata (lineage,
country, dates, sample count), classifies tips into the DAPT time windows
(train <= 2022-12-31 / time_val 2023 / test >= 2024-01-01 by first date), and
attaches recombination flags from the 3SEQ scan. Emits an annotation TSV and
two figures: the tree colored by time window, and the root-to-tip vs date
scatter with window shading.

Outputs:
  step8b_tip_annotation.tsv
  step8b_tree_windows.png / .pdf
  step8b_root_to_tip.png / .pdf
  step8b_annotation_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import Phylo

WINDOW_COLORS = {"train": "#4C72B0", "time_val": "#DD8452", "test": "#55A868", "unknown": "#C8C8C8"}
WINDOW_BOUNDARIES = [date(2022, 12, 31), date(2023, 12, 31)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, help="IQ-TREE2 .treefile")
    parser.add_argument("--haplotype-summary", required=True, help="step8b_haplotype_summary.tsv")
    parser.add_argument("--recombination-report", default="", help="step8b_recombination_report.json (optional)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ref-date", default="2019-12-30")
    return parser.parse_args()


def window_of(iso_date: str) -> str:
    try:
        d = date.fromisoformat(iso_date)
    except ValueError:
        return "unknown"
    if d <= WINDOW_BOUNDARIES[0]:
        return "train"
    if d <= WINDOW_BOUNDARIES[1]:
        return "time_val"
    return "test"


def read_summary(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return {row["haplotype_id"]: row for row in csv.DictReader(handle, delimiter="\t")}


def to_days(value: str) -> float:
    return date.fromisoformat(value).toordinal()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = read_summary(Path(args.haplotype_summary))
    tree = Phylo.read(Path(args.tree), "newick")
    tree.root_with_outgroup(tree.find_any(name="REF_WUHAN_HU_1"))

    recomb_lineages: set[str] = set()
    if args.recombination_report:
        report_path = Path(args.recombination_report)
        if report_path.exists():
            recomb_lineages = set(json.loads(report_path.read_text(encoding="utf-8"))
                                  .get("results", {}).get("flagged_recombinant_lineages", []))

    rows: list[dict[str, str | float]] = []
    for tip in tree.get_terminals():
        if not tip.name:
            continue
        info = summary.get(tip.name, {})
        first_date = info.get("first_date", "")
        window = "train" if tip.name == "REF_WUHAN_HU_1" else window_of(first_date)
        lineage = info.get("dominant_lineage", "REFERENCE" if tip.name == "REF_WUHAN_HU_1" else "unknown")
        rows.append({
            "haplotype_id": tip.name,
            "dominant_lineage": lineage,
            "first_date": first_date or (args.ref_date if tip.name == "REF_WUHAN_HU_1" else ""),
            "last_date": info.get("last_date", ""),
            "sample_count": info.get("sample_count", "1" if tip.name == "REF_WUHAN_HU_1" else ""),
            "dominant_country": info.get("dominant_country", ""),
            "dapt_window": window,
            "recombinant": "yes" if lineage in recomb_lineages else "no",
            "root_to_tip_distance": round(tree.distance(tip, tree.root), 6),
        })

    tsv_path = output_dir / "step8b_tip_annotation.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    # Figure 1: tree colored by DAPT window (BranchColor wants '#RRGGBB').
    for clade in tree.get_terminals():
        info = summary.get(clade.name, {})
        window = "train" if clade.name == "REF_WUHAN_HU_1" else window_of(info.get("first_date", ""))
        clade.color = WINDOW_COLORS[window]
    for clade in tree.get_nonterminals():
        clade.color = "#BBBBBB"

    fig, ax = plt.subplots(figsize=(14, 22))
    plt.rcParams["font.size"] = 1.0
    Phylo.draw(tree, axes=ax, show_confidence=False)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=8, label=k)
               for k, c in WINDOW_COLORS.items()]
    ax.legend(handles=handles, loc="upper right", fontsize=10, title="DAPT window")
    ax.set_title(f"Step 8b nucleotide tree ({len(rows)} haplotypes), rooted at Wuhan-Hu-1", fontsize=12)
    fig.savefig(output_dir / "step8b_tree_windows.png", dpi=150, bbox_inches="tight")
    fig.savefig(output_dir / "step8b_tree_windows.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: root-to-tip vs date, window shading + linear fit.
    dated_rows = [r for r in rows if r["first_date"]]
    xs = [to_days(str(r["first_date"])) for r in dated_rows]
    ys = [float(r["root_to_tip_distance"]) for r in dated_rows]
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    slope = cov / var_x if var_x else 0.0
    intercept = mean_y - slope * mean_x
    r2 = cov ** 2 / (var_x * sum((y - mean_y) ** 2 for y in ys)) if var_x else 0.0

    fig, ax = plt.subplots(figsize=(10, 6))
    for window in ("train", "time_val", "test", "unknown"):
        pts = [r for r in dated_rows if r["dapt_window"] == window]
        if pts:
            ax.scatter([to_days(str(r["first_date"])) for r in pts],
                       [float(r["root_to_tip_distance"]) for r in pts],
                       s=6, alpha=0.6, color=WINDOW_COLORS[window], label=window)
    for boundary in WINDOW_BOUNDARIES:
        ax.axvline(boundary.toordinal(), color="grey", linestyle="--", linewidth=1)
    x_fit = [min(xs), max(xs)]
    ax.plot(x_fit, [slope * x + intercept for x in x_fit], color="black", linewidth=1.5)
    ax.set_xlabel("Collection date (ordinal)")
    ax.set_ylabel("Root-to-tip distance (subs/site)")
    ax.set_title(f"Root-to-tip vs date — slope {slope * 365.25:.5f} subs/site/yr, R² {r2:.3f}")
    ax.legend()
    fig.savefig(output_dir / "step8b_root_to_tip.png", dpi=150, bbox_inches="tight")
    fig.savefig(output_dir / "step8b_root_to_tip.pdf", bbox_inches="tight")
    plt.close(fig)

    report = {
        "inputs": {"tree": str(Path(args.tree)), "haplotype_summary": str(Path(args.haplotype_summary))},
        "annotation": {
            "tip_count": len(rows),
            "window_counts": {w: sum(1 for r in rows if r["dapt_window"] == w) for w in WINDOW_COLORS},
            "recombinant_lineage_count": len(recomb_lineages),
            "recombinant_lineages": sorted(recomb_lineages),
            "rtt_slope_per_year": round(slope * 365.25, 6),
            "rtt_r2": round(r2, 4),
            "dated_tip_count": len(dated_rows),
        },
        "outputs": {
            "annotation_tsv": str(tsv_path),
            "tree_figure": str(output_dir / "step8b_tree_windows.png"),
            "rtt_figure": str(output_dir / "step8b_root_to_tip.png"),
        },
    }
    report_path = output_dir / "step8b_annotation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
