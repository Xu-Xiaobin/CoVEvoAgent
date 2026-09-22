#!/usr/bin/env python
import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Split a long-format DMS table into train/valid/test without leaking grouped variants "
            "across supervised splits."
        )
    )
    parser.add_argument("--input_file", required=True, help="Input DMS CSV/TSV long table.")
    parser.add_argument("--output_dir", required=True, help="Output directory.")
    parser.add_argument("--prefix", default="dms", help="Output file prefix.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_fraction", type=float, default=0.8)
    parser.add_argument("--valid_fraction", type=float, default=0.1)
    parser.add_argument("--test_fraction", type=float, default=0.1)
    parser.add_argument(
        "--group_by",
        nargs="+",
        default=["variant_id", "mutant_sequence"],
        help=(
            "Columns used to keep related rows in the same split. "
            "Rows sharing any non-empty value in these columns are kept together."
        ),
    )
    parser.add_argument(
        "--stratify_by",
        default="assay_name",
        help="Column used in the report for distribution checking. This script does not force exact stratification.",
    )
    parser.add_argument("--split_column", default="split")
    parser.add_argument("--assay_column", default="assay_name")
    parser.add_argument("--phenotype_column", default="phenotype")
    parser.add_argument("--score_column", default="score")
    parser.add_argument("--variant_id_column", default="variant_id")
    parser.add_argument("--mutation_column", default="mutation")
    parser.add_argument("--position_column", default="position")
    parser.add_argument("--mutant_sequence_column", default="mutant_sequence")
    parser.add_argument(
        "--valid_holdout_column",
        default=None,
        help="Column whose selected values should be assigned to valid before random group splitting.",
    )
    parser.add_argument(
        "--valid_holdout_values",
        default=None,
        help="Comma-separated values assigned to valid based on --valid_holdout_column.",
    )
    parser.add_argument("--valid_holdout_file", default=None, help="One holdout value per line for valid.")
    parser.add_argument(
        "--test_holdout_column",
        default=None,
        help="Column whose selected values should be assigned to test before random group splitting.",
    )
    parser.add_argument(
        "--test_holdout_values",
        default=None,
        help="Comma-separated values assigned to test based on --test_holdout_column.",
    )
    parser.add_argument("--test_holdout_file", default=None, help="One holdout value per line for test.")
    parser.add_argument(
        "--drop_missing_score",
        action="store_true",
        help="Drop rows where score column is missing or cannot be parsed as float.",
    )
    parser.add_argument(
        "--drop_missing_assay",
        action="store_true",
        help="Drop rows where assay column is empty.",
    )
    parser.add_argument(
        "--write_all_with_split",
        action="store_true",
        help="Also write prefix.all_with_split.tsv.",
    )
    return parser.parse_args()


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def save_json(obj: Dict, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def infer_delimiter(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".tsv") or lower.endswith(".txt"):
        return "\t"
    if lower.endswith(".csv"):
        return ","
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        sample = f.read(4096)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,")
        return dialect.delimiter
    except Exception:
        return "\t"


def read_table(path: str) -> Tuple[List[Dict[str, str]], List[str], str]:
    delimiter = infer_delimiter(path)
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"Input file has no header: {path}")
        rows = [dict(row) for row in reader]
    return rows, list(reader.fieldnames), delimiter


def write_tsv(path: str, rows: List[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_value_set(values_text: Optional[str], values_file: Optional[str]) -> set[str]:
    values: set[str] = set()
    if values_text:
        values.update(v.strip() for v in values_text.split(",") if v.strip())
    if values_file:
        with open(values_file, "r", encoding="utf-8", errors="replace") as f:
            values.update(line.strip() for line in f if line.strip() and not line.startswith("#"))
    return values


def require_columns(fieldnames: Sequence[str], columns: Iterable[Optional[str]]) -> None:
    fields = set(fieldnames)
    missing = [col for col in columns if col and col not in fields]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}. Available columns: {list(fieldnames)}")


def safe_float(text: str) -> Optional[float]:
    try:
        return float(str(text).strip())
    except Exception:
        return None


def qc_rows(rows: List[Dict[str, str]], args) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    kept = []
    counters = Counter()
    for row in rows:
        if args.drop_missing_score and safe_float(row.get(args.score_column, "")) is None:
            counters["drop_missing_or_invalid_score"] += 1
            continue
        if args.drop_missing_assay and not str(row.get(args.assay_column, "")).strip():
            counters["drop_missing_assay"] += 1
            continue
        kept.append(row)
    counters["kept"] = len(kept)
    counters["input"] = len(rows)
    return kept, dict(counters)


def build_groups(rows: List[Dict[str, str]], group_by: Sequence[str]) -> Dict[str, List[int]]:
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    first_seen: Dict[str, int] = {}
    for idx, row in enumerate(rows):
        has_key = False
        for col in group_by:
            val = str(row.get(col, "") or "").strip()
            if not val:
                continue
            has_key = True
            token = f"{col}={val}"
            if token in first_seen:
                union(idx, first_seen[token])
            else:
                first_seen[token] = idx
        if not has_key:
            first_seen[f"__row_without_group_key={idx}"] = idx

    groups_by_root: Dict[int, List[int]] = defaultdict(list)
    for idx in range(len(rows)):
        groups_by_root[find(idx)].append(idx)

    groups = {}
    for root, indices in groups_by_root.items():
        labels = []
        root_row = rows[root]
        for col in group_by:
            val = str(root_row.get(col, "") or "").strip()
            if val:
                labels.append(f"{col}={val}")
        group_key = "||".join(labels) if labels else f"__row_without_group_key={root}"
        groups[group_key] = indices
    return groups


def row_matches_holdout(row: Dict[str, str], column: Optional[str], values: set[str]) -> bool:
    if not column or not values:
        return False
    return str(row.get(column, "") or "").strip() in values


def assign_holdout_groups(
    rows: List[Dict[str, str]],
    groups: Dict[str, List[int]],
    column: Optional[str],
    values: set[str],
    split_name: str,
    assignments: Dict[str, str],
) -> None:
    if not column or not values:
        return
    for group_key, indices in groups.items():
        if group_key in assignments:
            continue
        if any(row_matches_holdout(rows[i], column, values) for i in indices):
            assignments[group_key] = split_name


def assign_remaining_groups(
    groups: Dict[str, List[int]],
    assignments: Dict[str, str],
    train_fraction: float,
    valid_fraction: float,
    seed: int,
) -> None:
    remaining = [k for k in groups.keys() if k not in assignments]
    rng = random.Random(seed)
    rng.shuffle(remaining)

    total_rows = sum(len(groups[k]) for k in remaining)
    train_target = total_rows * train_fraction
    valid_target = total_rows * valid_fraction

    train_rows = 0
    valid_rows = 0
    for group_key in remaining:
        n = len(groups[group_key])
        if train_rows < train_target:
            assignments[group_key] = "train"
            train_rows += n
        elif valid_rows < valid_target:
            assignments[group_key] = "valid"
            valid_rows += n
        else:
            assignments[group_key] = "test"


def split_rows(rows: List[Dict[str, str]], groups: Dict[str, List[int]], assignments: Dict[str, str]) -> Dict[str, List[Dict[str, str]]]:
    split_rows_by_name = {"train": [], "valid": [], "test": []}
    for group_key, indices in groups.items():
        split_name = assignments[group_key]
        for idx in indices:
            row = dict(rows[idx])
            row["split"] = split_name
            split_rows_by_name[split_name].append(row)
    return split_rows_by_name


def counts_by_column(rows: List[Dict[str, str]], column: str) -> Dict[str, int]:
    if not column:
        return {}
    return dict(Counter(str(row.get(column, "") or "__NA__") for row in rows))


def collect_values(rows: List[Dict[str, str]], column: str) -> set[str]:
    return {str(row.get(column, "") or "").strip() for row in rows if str(row.get(column, "") or "").strip()}


def leakage_report(split_rows_by_name: Dict[str, List[Dict[str, str]]], columns: Sequence[str]) -> Dict[str, Dict[str, int]]:
    out = {}
    for col in columns:
        if not col:
            continue
        train_vals = collect_values(split_rows_by_name["train"], col)
        valid_vals = collect_values(split_rows_by_name["valid"], col)
        test_vals = collect_values(split_rows_by_name["test"], col)
        out[col] = {
            "train_valid_overlap": len(train_vals & valid_vals),
            "train_test_overlap": len(train_vals & test_vals),
            "valid_test_overlap": len(valid_vals & test_vals),
        }
    return out


def summarize_split(split_rows_by_name: Dict[str, List[Dict[str, str]]], args) -> Dict[str, Dict[str, object]]:
    summary = {}
    for split_name, split_rows_ in split_rows_by_name.items():
        summary[split_name] = {
            "n_rows": len(split_rows_),
            "n_variant_id": len(collect_values(split_rows_, args.variant_id_column)),
            "n_mutation": len(collect_values(split_rows_, args.mutation_column)),
            "n_position": len(collect_values(split_rows_, args.position_column)),
            "n_mutant_sequence": len(collect_values(split_rows_, args.mutant_sequence_column)),
            "by_assay": counts_by_column(split_rows_, args.assay_column),
            "by_phenotype": counts_by_column(split_rows_, args.phenotype_column),
            "by_stratify_column": counts_by_column(split_rows_, args.stratify_by),
        }
    return summary


def validate_fractions(train_fraction: float, valid_fraction: float, test_fraction: float) -> None:
    total = train_fraction + valid_fraction + test_fraction
    if min(train_fraction, valid_fraction, test_fraction) < 0:
        raise ValueError("Fractions must be non-negative.")
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"train/valid/test fractions must sum to 1.0, got {total:.6f} "
            f"({train_fraction}, {valid_fraction}, {test_fraction})."
        )


def main():
    args = parse_args()
    validate_fractions(args.train_fraction, args.valid_fraction, args.test_fraction)
    rows, fieldnames, delimiter = read_table(args.input_file)
    require_columns(
        fieldnames,
        [
            *args.group_by,
            args.assay_column,
            args.phenotype_column,
            args.score_column,
            args.stratify_by,
            args.valid_holdout_column,
            args.test_holdout_column,
        ],
    )

    rows, qc_report = qc_rows(rows, args)
    groups = build_groups(rows, args.group_by)

    valid_holdout_values = read_value_set(args.valid_holdout_values, args.valid_holdout_file)
    test_holdout_values = read_value_set(args.test_holdout_values, args.test_holdout_file)

    assignments: Dict[str, str] = {}
    assign_holdout_groups(
        rows=rows,
        groups=groups,
        column=args.test_holdout_column,
        values=test_holdout_values,
        split_name="test",
        assignments=assignments,
    )
    assign_holdout_groups(
        rows=rows,
        groups=groups,
        column=args.valid_holdout_column,
        values=valid_holdout_values,
        split_name="valid",
        assignments=assignments,
    )
    assign_remaining_groups(
        groups=groups,
        assignments=assignments,
        train_fraction=args.train_fraction,
        valid_fraction=args.valid_fraction,
        seed=args.seed,
    )

    split_rows_by_name = split_rows(rows, groups, assignments)

    out_fieldnames = list(fieldnames)
    if args.split_column not in out_fieldnames:
        out_fieldnames.append(args.split_column)
    if args.split_column != "split":
        for split_name, split_rows_ in split_rows_by_name.items():
            for row in split_rows_:
                row[args.split_column] = split_name
        if args.split_column not in out_fieldnames:
            out_fieldnames.append(args.split_column)

    ensure_dir(args.output_dir)
    output_files = {}
    for split_name in ["train", "valid", "test"]:
        path = os.path.join(args.output_dir, f"{args.prefix}_{split_name}.tsv")
        write_tsv(path, split_rows_by_name[split_name], out_fieldnames)
        output_files[split_name] = path

    all_with_split_path = None
    if args.write_all_with_split:
        all_rows = split_rows_by_name["train"] + split_rows_by_name["valid"] + split_rows_by_name["test"]
        all_with_split_path = os.path.join(args.output_dir, f"{args.prefix}_all_with_split.tsv")
        write_tsv(all_with_split_path, all_rows, out_fieldnames)

    leakage_columns = list(dict.fromkeys([*args.group_by, args.variant_id_column, args.mutation_column, args.mutant_sequence_column]))
    report = {
        "input_file": args.input_file,
        "input_delimiter": "\\t" if delimiter == "\t" else delimiter,
        "output_dir": args.output_dir,
        "output_files": output_files,
        "all_with_split_file": all_with_split_path,
        "seed": args.seed,
        "fractions": {
            "train": args.train_fraction,
            "valid": args.valid_fraction,
            "test": args.test_fraction,
        },
        "group_by": args.group_by,
        "n_groups": len(groups),
        "qc": qc_report,
        "holdout": {
            "valid": {
                "column": args.valid_holdout_column,
                "n_values": len(valid_holdout_values),
            },
            "test": {
                "column": args.test_holdout_column,
                "n_values": len(test_holdout_values),
            },
        },
        "split_summary": summarize_split(split_rows_by_name, args),
        "leakage_check": leakage_report(split_rows_by_name, leakage_columns),
    }
    report_path = os.path.join(args.output_dir, f"{args.prefix}_split_report.json")
    save_json(report, report_path)

    print(json.dumps({"output_files": output_files, "report": report_path}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
