#!/usr/bin/env python
"""Remove configured assay outliers from a DMS training split only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--valid_file", required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--prefix", default="dms_v2_position_noextreme")
    parser.add_argument("--assay_name", default="ACE2_binding")
    parser.add_argument("--max_train_score", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train_file, sep="\t", low_memory=False)
    valid = pd.read_csv(args.valid_file, sep="\t", low_memory=False)
    test = pd.read_csv(args.test_file, sep="\t", low_memory=False)

    score = pd.to_numeric(train["score"], errors="coerce")
    remove_mask = (train["assay_name"] == args.assay_name) & (score > args.max_train_score)
    removed = train.loc[remove_mask].copy().sort_values("score", ascending=False)
    filtered_train = train.loc[~remove_mask].copy()

    train_out = output_dir / f"{args.prefix}_train.tsv"
    valid_out = output_dir / f"{args.prefix}_valid.tsv"
    test_out = output_dir / f"{args.prefix}_test.tsv"
    removed_out = output_dir / f"{args.prefix}_removed_train_outliers.tsv"
    report_out = output_dir / f"{args.prefix}_outlier_filter_report.json"

    filtered_train.to_csv(train_out, sep="\t", index=False)
    valid.to_csv(valid_out, sep="\t", index=False)
    test.to_csv(test_out, sep="\t", index=False)
    removed.to_csv(removed_out, sep="\t", index=False)

    report = {
        "policy": {
            "scope": "train_only",
            "assay_name": args.assay_name,
            "remove_if_score_gt": args.max_train_score,
            "valid_test_policy": "unchanged",
        },
        "counts": {
            "train_before": int(len(train)),
            "train_removed": int(len(removed)),
            "train_after": int(len(filtered_train)),
            "valid": int(len(valid)),
            "test": int(len(test)),
        },
        "removed_score_summary": {
            "min": float(removed["score"].min()) if len(removed) else None,
            "median": float(removed["score"].median()) if len(removed) else None,
            "max": float(removed["score"].max()) if len(removed) else None,
        },
        "output_files": {
            "train": str(train_out),
            "valid": str(valid_out),
            "test": str(test_out),
            "removed_train_outliers": str(removed_out),
        },
    }
    report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
