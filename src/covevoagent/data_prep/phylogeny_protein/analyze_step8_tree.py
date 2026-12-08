#!/usr/bin/env python3
"""Root, annotate, summarize, and visualize the Step 8 Spike protein tree."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import AlignIO, Phylo
from scipy.stats import pearsonr, spearmanr


sys.setrecursionlimit(100_000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alignment", required=True)
    parser.add_argument("--tree", required=True)
    parser.add_argument("--haplotype-summary", required=True)
    parser.add_argument("--sample-map", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-lineages", type=int, default=20)
    return parser.parse_args()


def decimal_year(value: str) -> float:
    date = dt.date.fromisoformat(value)
    start = dt.date(date.year, 1, 1)
    end = dt.date(date.year + 1, 1, 1)
    return date.year + (date - start).days / (end - start).days


def save_figure(fig, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def tree_layout(tree):
    depths = tree.depths()
    if not max(depths.values()):
        depths = tree.depths(unit_branch_lengths=True)
    terminals = tree.get_terminals()
    y = {terminal: index for index, terminal in enumerate(terminals)}

    def assign_internal(clade):
        if clade in y:
            return y[clade]
        child_y = [assign_internal(child) for child in clade.clades]
        y[clade] = (min(child_y) + max(child_y)) / 2
        return y[clade]

    assign_internal(tree.root)
    return depths, y


def main() -> None:
    import seaborn as sns

    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    hap = pd.read_csv(args.haplotype_summary, sep="\t")
    sample_map = pd.read_csv(args.sample_map, sep="\t")
    hap_by_id = hap.set_index("haplotype_id").to_dict("index")

    alignment = AlignIO.read(args.alignment, "fasta")
    alignment_length = alignment.get_alignment_length()
    alignment_sequences = len(alignment)
    variable_columns = 0
    informative_columns = 0
    gap_columns = 0
    for index in range(alignment_length):
        states = Counter(str(record.seq[index]) for record in alignment)
        non_gap = {state: count for state, count in states.items() if state not in {"-", "X"}}
        if "-" in states:
            gap_columns += 1
        if len(non_gap) > 1:
            variable_columns += 1
        if sum(count >= 2 for count in non_gap.values()) >= 2:
            informative_columns += 1

    tree = Phylo.read(args.tree, "newick")
    reference_tip = next((tip for tip in tree.get_terminals() if tip.name == "REF_WUHAN_HU_1"), None)
    if reference_tip is None:
        raise ValueError("REF_WUHAN_HU_1 is absent from the inferred tree")
    tree.root_with_outgroup(reference_tip)
    rooted_tree_path = output_dir / "step8_spike_fasttree_rooted.nwk"
    Phylo.write(tree, rooted_tree_path, "newick")

    terminals = tree.get_terminals()
    branch_lengths = [
        clade.branch_length
        for clade in tree.find_clades()
        if clade.branch_length is not None
    ]
    support_values = [
        float(clade.confidence)
        for clade in tree.get_nonterminals()
        if clade.confidence is not None
    ]
    negative_branch_count = sum(value < 0 for value in branch_lengths)

    tip_rows = []
    for tip in terminals:
        if tip.name == "REF_WUHAN_HU_1":
            continue
        metadata = hap_by_id.get(tip.name)
        if metadata is None:
            raise ValueError(f"Tree tip missing from haplotype summary: {tip.name}")
        tip_rows.append(
            {
                "haplotype_id": tip.name,
                "root_to_tip_distance": tree.distance(tree.root, tip),
                **metadata,
            }
        )
    tip_metrics = pd.DataFrame(tip_rows)
    tip_metrics["decimal_first_date"] = tip_metrics["first_date"].map(decimal_year)
    tip_metrics.to_csv(output_dir / "step8_tree_tip_metrics.tsv", sep="\t", index=False)

    pearson = pearsonr(tip_metrics["decimal_first_date"], tip_metrics["root_to_tip_distance"])
    spearman = spearmanr(tip_metrics["decimal_first_date"], tip_metrics["root_to_tip_distance"])

    lineage_summary = (
        sample_map.groupby("lineage", dropna=False)
        .agg(
            sample_count=("epi_isl_id", "size"),
            haplotype_count=("haplotype_id", "nunique"),
            first_date=("sample_collection_date", "min"),
            last_date=("sample_collection_date", "max"),
            country_count=("country", "nunique"),
        )
        .reset_index()
        .sort_values(["sample_count", "haplotype_count"], ascending=False)
    )
    lineage_summary["samples_per_haplotype"] = (
        lineage_summary["sample_count"] / lineage_summary["haplotype_count"]
    )
    lineage_summary.to_csv(output_dir / "step8_lineage_summary.tsv", sep="\t", index=False)

    yearly = sample_map.assign(
        year=sample_map["sample_collection_date"].str.slice(0, 4).astype(int)
    ).groupby("year").agg(
        sample_count=("epi_isl_id", "size"),
        haplotype_count=("haplotype_id", "nunique"),
        lineage_count=("lineage", "nunique"),
        country_count=("country", "nunique"),
    )
    yearly.to_csv(output_dir / "step8_yearly_coverage.tsv", sep="\t")

    fig, ax = plt.subplots(figsize=(9, 5))
    length_counts = sample_map.merge(
        hap[["haplotype_id", "sequence_length"]], on="haplotype_id", how="left"
    )["sequence_length"].value_counts().sort_index()
    ax.bar(length_counts.index.astype(str), length_counts.values, color="#277da1")
    ax.set(xlabel="Spike protein length (aa)", ylabel="Samples", title="Step 8 sequence-length QC")
    save_figure(fig, output_dir, "01_sequence_length_qc")

    fig, ax = plt.subplots(figsize=(9, 5))
    sizes = hap["sample_count"].sort_values(ascending=False).to_numpy()
    ax.loglog(np.arange(1, len(sizes) + 1), sizes, color="#f3722c", linewidth=1.5)
    ax.set(
        xlabel="Haplotype rank",
        ylabel="Samples per haplotype",
        title="Exact Spike haplotype abundance",
    )
    save_figure(fig, output_dir, "02_haplotype_rank_abundance")

    fig, ax = plt.subplots(figsize=(9, 5))
    yearly[["sample_count", "haplotype_count", "lineage_count"]].plot(
        marker="o", ax=ax, color=["#277da1", "#f3722c", "#43aa8b"]
    )
    ax.set(xlabel="Collection year", ylabel="Count", title="Temporal coverage of the Step 8 subset")
    save_figure(fig, output_dir, "03_yearly_sampling_coverage")

    depths, y = tree_layout(tree)
    fig, ax = plt.subplots(figsize=(12, 14))
    for clade in tree.find_clades(order="preorder"):
        if not clade.clades:
            continue
        child_y = [y[child] for child in clade.clades]
        ax.plot([depths[clade], depths[clade]], [min(child_y), max(child_y)], color="#b8b8b8", lw=0.15)
        for child in clade.clades:
            ax.plot([depths[clade], depths[child]], [y[child], y[child]], color="#b8b8b8", lw=0.15)
    tip_x, tip_y, tip_year = [], [], []
    for tip in terminals:
        if tip.name == "REF_WUHAN_HU_1":
            continue
        tip_x.append(depths[tip])
        tip_y.append(y[tip])
        tip_year.append(int(str(hap_by_id[tip.name]["first_date"])[:4]))
    points = ax.scatter(tip_x, tip_y, c=tip_year, cmap="viridis", s=2, alpha=0.8, linewidths=0)
    fig.colorbar(points, ax=ax, label="First collection year")
    ax.set(xlabel="Amino-acid substitutions per site", ylabel="Haplotypes", title="Rooted Spike protein phylogeny")
    ax.set_yticks([])
    save_figure(fig, output_dir, "04_spike_phylogeny_overview")

    fig, ax = plt.subplots(figsize=(9, 5))
    scatter = ax.scatter(
        tip_metrics["decimal_first_date"],
        tip_metrics["root_to_tip_distance"],
        c=np.log10(tip_metrics["sample_count"] + 1),
        cmap="magma",
        s=9,
        alpha=0.55,
        linewidths=0,
    )
    slope, intercept = np.polyfit(
        tip_metrics["decimal_first_date"], tip_metrics["root_to_tip_distance"], 1
    )
    x_values = np.linspace(tip_metrics["decimal_first_date"].min(), tip_metrics["decimal_first_date"].max(), 200)
    ax.plot(x_values, slope * x_values + intercept, color="black", lw=1.5)
    fig.colorbar(scatter, ax=ax, label="log10(samples per haplotype + 1)")
    ax.set(
        xlabel="First collection date (decimal year)",
        ylabel="Root-to-tip amino-acid distance",
        title=f"Temporal signal: Spearman r={spearman.statistic:.3f}",
    )
    save_figure(fig, output_dir, "05_root_to_tip_temporal_signal")

    top_lineages = lineage_summary.head(args.top_lineages).sort_values("sample_count")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top_lineages["lineage"], top_lineages["sample_count"], color="#577590")
    ax.set(xlabel="Samples", ylabel="Lineage", title=f"Top {args.top_lineages} lineages in the Step 8 subset")
    save_figure(fig, output_dir, "06_top_lineage_sample_counts")

    report = {
        "alignment": {
            "sequence_count": alignment_sequences,
            "alignment_length": alignment_length,
            "variable_columns": variable_columns,
            "parsimony_informative_columns": informative_columns,
            "columns_with_gaps": gap_columns,
        },
        "tree": {
            "terminal_count": len(terminals),
            "haplotype_terminal_count": len(terminals) - 1,
            "reference_tip": "REF_WUHAN_HU_1",
            "rooted_tree": str(rooted_tree_path),
            "negative_branch_count": negative_branch_count,
            "total_branch_length": float(sum(branch_lengths)),
            "mean_root_to_tip_distance": float(tip_metrics["root_to_tip_distance"].mean()),
            "median_root_to_tip_distance": float(tip_metrics["root_to_tip_distance"].median()),
            "sh_like_support_count": len(support_values),
            "sh_like_support_median": float(np.median(support_values)),
            "sh_like_support_q25": float(np.quantile(support_values, 0.25)),
            "sh_like_support_q75": float(np.quantile(support_values, 0.75)),
            "sh_like_support_ge_0_8_fraction": float(
                np.mean(np.asarray(support_values) >= 0.8)
            ),
        },
        "temporal_signal": {
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "spearman_r": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
            "linear_slope_substitutions_per_site_per_year": float(slope),
            "interpretation": (
                "Exploratory root-to-tip association on a Spike amino-acid tree; "
                "the slope is not a calibrated nucleotide molecular-clock rate."
            ),
        },
        "coverage": {
            "sample_count": int(len(sample_map)),
            "haplotype_count": int(hap["haplotype_id"].nunique()),
            "lineage_count": int(sample_map["lineage"].nunique()),
            "country_count": int(sample_map["country"].nunique()),
            "date_min": str(sample_map["sample_collection_date"].min()),
            "date_max": str(sample_map["sample_collection_date"].max()),
        },
    }
    with (output_dir / "step8_tree_analysis_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
