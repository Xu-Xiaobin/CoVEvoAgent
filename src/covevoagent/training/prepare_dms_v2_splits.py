#!/usr/bin/env python
"""Standardize DMS v2 assay tables for ESM DMS SFT."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ALLOWED_AA = set("ACDEFGHIKLMNPQRSTVWYX")
TARGET_MAP = {"Wuhan-Hu-1": "Wuhan_Hu_1", "Wuhan_Hu_1": "Wuhan_Hu_1"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding_file", required=True)
    parser.add_argument("--expression_file", required=True)
    parser.add_argument("--escape_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--keep_wt_controls",
        action="store_true",
        help="Keep one WT identity control per target and assay. Default: remove all identity controls.",
    )
    return parser.parse_args()


def validate_table(frame: pd.DataFrame, source_file: str) -> dict:
    required = {
        "variant_id",
        "target",
        "coordinate_system",
        "mutation",
        "position",
        "wt_aa",
        "mut_aa",
        "assay_name",
        "phenotype",
        "score",
        "wt_sequence",
        "mutant_sequence",
        "augmented_wt_sequence",
        "augmented_mutant_sequence",
        "model_input_region",
        "model_input_start_1based",
        "model_input_end_1based",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{source_file}: missing required columns: {missing}")

    problems: list[str] = []
    core_diffs: list[int] = []
    augmented_diffs: list[int] = []
    identity_mask: list[bool] = []
    for index, row in frame.iterrows():
        wt = str(row["wt_sequence"]).strip().upper()
        mut = str(row["mutant_sequence"]).strip().upper()
        aug_wt = str(row["augmented_wt_sequence"]).strip().upper()
        aug_mut = str(row["augmented_mutant_sequence"]).strip().upper()
        position = int(row["position"])
        wt_aa = str(row["wt_aa"]).strip().upper()
        mut_aa = str(row["mut_aa"]).strip().upper()

        if len(wt) != 201 or len(mut) != 201:
            problems.append(f"row={index}: core sequence length is not 201")
        if len(aug_wt) != 223 or len(aug_mut) != 223:
            problems.append(f"row={index}: augmented sequence length is not 223")
        for name, sequence in [
            ("wt_sequence", wt),
            ("mutant_sequence", mut),
            ("augmented_wt_sequence", aug_wt),
            ("augmented_mutant_sequence", aug_mut),
        ]:
            illegal = sorted(set(sequence) - ALLOWED_AA)
            if illegal:
                problems.append(f"row={index}: {name} illegal={illegal}")

        if aug_wt[12:213] != wt or aug_mut[12:213] != mut:
            problems.append(f"row={index}: augmented/core sequence mismatch")
        if (
            str(row["coordinate_system"]) != "spike_1based"
            or int(row["model_input_start_1based"]) != 319
            or int(row["model_input_end_1based"]) != 541
            or str(row["model_input_region"]) != "rbd_319_541"
        ):
            problems.append(f"row={index}: invalid coordinate metadata")

        core_pos = position - 331
        augmented_pos = position - 319
        if not (0 <= core_pos < 201 and 0 <= augmented_pos < 223):
            problems.append(f"row={index}: position outside sequence")
        elif not (
            wt[core_pos] == wt_aa
            and mut[core_pos] == mut_aa
            and aug_wt[augmented_pos] == wt_aa
            and aug_mut[augmented_pos] == mut_aa
        ):
            problems.append(f"row={index}: mutation/sequence inconsistency")

        core_diffs.append(sum(a != b for a, b in zip(wt, mut)))
        augmented_diffs.append(sum(a != b for a, b in zip(aug_wt, aug_mut)))
        identity_mask.append(wt == mut)

    if problems:
        raise ValueError(f"{source_file}: validation failed; examples={problems[:10]}")

    score = pd.to_numeric(frame["score"], errors="coerce")
    return {
        "source_file": source_file,
        "input_rows": int(len(frame)),
        "missing_score": int(score.isna().sum()),
        "nonpositive_score": int((score.dropna() <= 0).sum()),
        "identity_controls": int(sum(identity_mask)),
        "core_sequence_lengths": frame["mutant_sequence"].astype(str).str.len().value_counts().sort_index().to_dict(),
        "augmented_sequence_lengths": (
            frame["augmented_mutant_sequence"].astype(str).str.len().value_counts().sort_index().to_dict()
        ),
        "core_difference_counts": pd.Series(core_diffs).value_counts().sort_index().to_dict(),
        "augmented_difference_counts": pd.Series(augmented_diffs).value_counts().sort_index().to_dict(),
        "position_min": int(frame["position"].min()),
        "position_max": int(frame["position"].max()),
    }


def score_summary(frame: pd.DataFrame) -> dict:
    output = {}
    for assay, subset in frame.groupby("assay_name", sort=True):
        values = subset["score_raw"].astype(float)
        output[assay] = {
            "count": int(len(values)),
            "min": float(values.min()),
            "q01": float(values.quantile(0.01)),
            "median": float(values.median()),
            "mean": float(values.mean()),
            "q99": float(values.quantile(0.99)),
            "max": float(values.max()),
        }
    return output


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = [
        Path(args.binding_file),
        Path(args.expression_file),
        Path(args.escape_file),
    ]
    frames: list[pd.DataFrame] = []
    validation_reports = []
    for path in input_paths:
        frame = pd.read_csv(path, low_memory=False)
        validation_reports.append(validate_table(frame, path.name))
        frame["source_file"] = path.name
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["target_original"] = combined["target"]
    combined["target"] = combined["target"].replace(TARGET_MAP)
    combined["variant_id"] = combined["target"].astype(str) + ":" + combined["mutation"].astype(str)
    combined["score_raw"] = pd.to_numeric(combined["score"], errors="coerce")
    combined["is_identity_control"] = (
        combined["wt_sequence"].astype(str) == combined["mutant_sequence"].astype(str)
    )

    input_rows = len(combined)
    missing_score_rows = int(combined["score_raw"].isna().sum())
    combined = combined.loc[combined["score_raw"].notna()].copy()

    identity_rows_before = int(combined["is_identity_control"].sum())
    if args.keep_wt_controls:
        mutants = combined.loc[~combined["is_identity_control"]].copy()
        controls = (
            combined.loc[combined["is_identity_control"]]
            .sort_values(["target", "assay_name", "position", "variant_id"])
            .groupby(["target", "assay_name"], as_index=False, sort=True)
            .head(1)
        )
        combined = pd.concat([mutants, controls], ignore_index=True, sort=False)
    else:
        combined = combined.loc[~combined["is_identity_control"]].copy()

    combined["sequence"] = combined["augmented_mutant_sequence"].astype(str)
    combined["sequence_length"] = combined["sequence"].str.len()
    combined["core_experiment_start_1based"] = 331
    combined["core_experiment_end_1based"] = 531
    combined["core_experiment_length"] = 201
    combined["model_input_length"] = 223
    combined["flank_source"] = "Wuhan_Hu_1_WT"
    combined["score_transform"] = "raw"
    combined["score"] = combined["score_raw"]

    combined = combined.sort_values(
        ["position", "mutation", "target", "assay_name", "variant_id"],
        kind="stable",
    ).reset_index(drop=True)

    duplicate_key_count = int(combined.duplicated(["variant_id", "assay_name"]).sum())
    if duplicate_key_count:
        raise ValueError(f"Duplicate variant_id + assay_name rows after standardization: {duplicate_key_count}")
    if set(combined["sequence_length"]) != {223}:
        raise ValueError("Prepared model input sequences are not uniformly 223 aa")
    if combined["score"].isna().any():
        raise ValueError("Prepared table still contains missing score")

    preferred_columns = [
        "variant_id",
        "target",
        "target_original",
        "coordinate_system",
        "mutation",
        "position",
        "wt_aa",
        "mut_aa",
        "assay_name",
        "phenotype",
        "score",
        "score_raw",
        "score_transform",
        "sequence",
        "sequence_length",
        "wt_sequence",
        "mutant_sequence",
        "augmented_wt_sequence",
        "augmented_mutant_sequence",
        "model_input_region",
        "model_input_start_1based",
        "model_input_end_1based",
        "model_input_length",
        "core_experiment_start_1based",
        "core_experiment_end_1based",
        "core_experiment_length",
        "flank_source",
        "is_identity_control",
        "source_file",
        "antibody_name",
        "antibody_full_name",
        "antibody_class",
        "antibody_epitope",
        "serum_or_donor_id",
        "source_study",
        "pubmed_id",
        "is_key_escape_site",
        "site_total_escape",
        "site_max_escape",
        "notes",
    ]
    output_columns = [column for column in preferred_columns if column in combined.columns]
    raw_path = output_dir / "dms_v2_standardized_raw.tsv"
    combined.to_csv(raw_path, sep="\t", index=False, columns=output_columns)

    transformed = combined.copy()
    ratio_mask = transformed["assay_name"].isin(["ACE2_binding", "RBD_expression"])
    transformed.loc[ratio_mask, "score"] = np.log2(transformed.loc[ratio_mask, "score_raw"])
    transformed.loc[ratio_mask, "score_transform"] = "log2_ratio"
    transformed.loc[~ratio_mask, "score_transform"] = "raw_escape_fraction"
    transformed_path = output_dir / "dms_v2_standardized_log2_sensitivity.tsv"
    transformed.to_csv(transformed_path, sep="\t", index=False, columns=output_columns)

    report = {
        "inputs": [str(path) for path in input_paths],
        "validation": validation_reports,
        "processing": {
            "input_rows": int(input_rows),
            "dropped_missing_score": missing_score_rows,
            "identity_controls_before_filter": identity_rows_before,
            "identity_control_policy": (
                "one_per_target_assay" if args.keep_wt_controls else "drop_all"
            ),
            "kept_identity_controls": int(combined["is_identity_control"].sum()),
            "output_rows": int(len(combined)),
            "duplicate_variant_assay_keys": duplicate_key_count,
            "target_normalization": TARGET_MAP,
            "model_input_column": "augmented_mutant_sequence",
            "model_input_region": "Spike 319-541",
            "experimental_core_region": "Spike 331-531",
            "flank_policy": "Wuhan-Hu-1 WT residues 319-330 and 532-541",
        },
        "output_by_assay": combined["assay_name"].value_counts().sort_index().to_dict(),
        "output_by_target": combined["target"].value_counts().sort_index().to_dict(),
        "output_by_phenotype": combined["phenotype"].value_counts().sort_index().to_dict(),
        "unique": {
            "variant_id": int(combined["variant_id"].nunique()),
            "mutation": int(combined["mutation"].nunique()),
            "position": int(combined["position"].nunique()),
            "model_input_sequence": int(combined["sequence"].nunique()),
        },
        "raw_score_summary": score_summary(combined),
        "outputs": {
            "raw_labels": str(raw_path),
            "log2_sensitivity": str(transformed_path),
        },
    }
    report_path = output_dir / "dms_v2_preparation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
