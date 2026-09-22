#!/usr/bin/env python
"""Validate prepared DMS v2 splits and write an auditable dataset manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


SPLITS = ("train", "valid", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mode(prepared_dir: Path, mode: str, prefix: str) -> dict[str, pd.DataFrame]:
    return {
        split: pd.read_csv(
            prepared_dir / mode / f"{prefix}_{split}.tsv",
            sep="\t",
            low_memory=False,
        )
        for split in SPLITS
    }


def overlap_count(frames: dict[str, pd.DataFrame], column: str, left: str, right: str) -> int:
    return len(set(frames[left][column].dropna()) & set(frames[right][column].dropna()))


def validate_mode(frames: dict[str, pd.DataFrame], group_column: str) -> dict:
    report = {"splits": {}, "overlap": {}}
    for split, frame in frames.items():
        if frame["score"].isna().any():
            raise ValueError(f"{split}: missing score remains")
        if set(frame["sequence"].astype(str).str.len()) != {223}:
            raise ValueError(f"{split}: non-223-aa model input detected")
        if frame.duplicated(["variant_id", "assay_name"]).any():
            raise ValueError(f"{split}: duplicate variant_id + assay_name")
        report["splits"][split] = {
            "rows": int(len(frame)),
            "positions": int(frame["position"].nunique()),
            "mutations": int(frame["mutation"].nunique()),
            "variants": int(frame["variant_id"].nunique()),
            "sequences": int(frame["sequence"].nunique()),
            "by_assay": frame["assay_name"].value_counts().sort_index().to_dict(),
            "by_target": frame["target"].value_counts().sort_index().to_dict(),
        }

    for column in [group_column, "position", "mutation", "variant_id", "sequence"]:
        report["overlap"][column] = {
            f"{left}_{right}": overlap_count(frames, column, left, right)
            for left, right in [("train", "valid"), ("train", "test"), ("valid", "test")]
        }
    if any(report["overlap"][group_column].values()):
        raise ValueError(f"Leakage detected for grouping column: {group_column}")
    return report


def main() -> None:
    args = parse_args()
    prepared_dir = Path(args.prepared_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    position = load_mode(prepared_dir, "position_holdout", "dms_v2_position")
    mutation = load_mode(prepared_dir, "mutation_holdout", "dms_v2_mutation")
    position_report = validate_mode(position, "position")
    mutation_report = validate_mode(mutation, "mutation")

    position_assignments = []
    for split, frame in position.items():
        grouped = (
            frame.groupby("position")
            .agg(
                row_count=("variant_id", "size"),
                mutation_count=("mutation", "nunique"),
                variant_count=("variant_id", "nunique"),
                assay_count=("assay_name", "nunique"),
                target_count=("target", "nunique"),
            )
            .reset_index()
        )
        grouped.insert(1, "split", split)
        position_assignments.append(grouped)
    position_assignment_table = pd.concat(position_assignments, ignore_index=True).sort_values("position")
    position_assignment_path = output_dir / "dms_v2_position_assignments.tsv"
    position_assignment_table.to_csv(position_assignment_path, sep="\t", index=False)

    distribution_rows = []
    for mode, frames in [("position_holdout", position), ("mutation_holdout", mutation)]:
        for split, frame in frames.items():
            for (assay, target), subset in frame.groupby(["assay_name", "target"], sort=True):
                score = subset["score"].astype(float)
                distribution_rows.append(
                    {
                        "mode": mode,
                        "split": split,
                        "assay_name": assay,
                        "target": target,
                        "n_rows": len(subset),
                        "n_positions": subset["position"].nunique(),
                        "score_min": score.min(),
                        "score_median": score.median(),
                        "score_mean": score.mean(),
                        "score_max": score.max(),
                    }
                )
    distribution_path = output_dir / "dms_v2_split_assay_target_summary.tsv"
    pd.DataFrame(distribution_rows).to_csv(distribution_path, sep="\t", index=False)

    manifest_path = output_dir / "dms_v2_dataset_manifest.json"
    data_files = sorted(
        path
        for path in prepared_dir.rglob("*")
        if path.is_file()
        and path.suffix in {".tsv", ".json"}
        and path.resolve() != manifest_path.resolve()
    )
    manifest = {
        "position_holdout": position_report,
        "mutation_holdout": mutation_report,
        "position_assignments": str(position_assignment_path),
        "split_assay_target_summary": str(distribution_path),
        "files": {
            str(path.relative_to(prepared_dir)): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in data_files
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
