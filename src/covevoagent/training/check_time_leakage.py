#!/usr/bin/env python
import argparse
import csv
import datetime as dt
import itertools
import logging
import os
import sys
from collections import Counter
from typing import Dict, Optional, Set, Tuple


from covevoagent.models.train_utils import deep_update, parse_kv_overrides, save_json, setup_logging
from covevoagent.config_loader import load_config
from covevoagent import paths


LOGGER = logging.getLogger("check_time_leakage")


def parse_args():
    parser = argparse.ArgumentParser(description="Check time-window leakage for prepared train/time_val/test TSV splits.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", nargs="*", default=None, help="Dotted key overrides key=value")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--time_val_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--sample_limit", type=int, default=20)
    parser.add_argument("--fail_on_violation", action="store_true")
    return parser.parse_args()


def _unique_nonempty(items):
    out = []
    seen = set()
    for x in items:
        if x is None:
            continue
        token = str(x).strip()
        if token == "" or token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def normalize_split_name(raw_split: str) -> str:
    token = (raw_split or "").strip().lower()
    if token in {"valid", "val", "validation", "time_val"}:
        return "time_val"
    if token in {"test", "heldout_test"}:
        return "test"
    if token in {"lineage_val", "lineage_validation"}:
        return "lineage_val"
    if token in {"random_val", "random_validation"}:
        return "random_val"
    return "train"


def parse_date_safe(value: str) -> Optional[dt.date]:
    token = str(value or "").strip()
    if token == "":
        return None
    token = token.replace("/", "-")
    token = token[:10] if len(token) >= 10 else token
    try:
        return dt.date.fromisoformat(token)
    except ValueError:
        return None


def expected_window_ok(split_name: str, d: dt.date, time_holdout_start: dt.date, test_holdout_start: dt.date) -> bool:
    if split_name == "train":
        return d < time_holdout_start
    if split_name == "time_val":
        return time_holdout_start <= d < test_holdout_start
    if split_name == "test":
        return d >= test_holdout_start
    return True


def analyze_split(
    split_name: str,
    path: str,
    cfg: dict,
    time_holdout_start: dt.date,
    test_holdout_start: dt.date,
    sample_limit: int,
) -> Tuple[dict, Set[str]]:
    data_cfg = cfg.get("data", {})
    date_candidates = _unique_nonempty(
        [
            data_cfg.get("date_column"),
            "collection_date",
            "sample_collection_date",
            "sample_date",
            "date",
        ]
    )
    id_candidates = _unique_nonempty(
        [
            "sequence_id",
            data_cfg.get("sequence_id_column"),
            "epi_isl_id",
            "id",
        ]
    )
    split_candidates = _unique_nonempty(
        [
            "split",
            data_cfg.get("split_column"),
        ]
    )

    report = {
        "path": path,
        "rows_total": 0,
        "date_column_used": None,
        "id_column_used": None,
        "split_column_used": None,
        "date_missing_count": 0,
        "date_parse_error_count": 0,
        "date_window_violation_count": 0,
        "split_label_mismatch_count": 0,
        "date_min": None,
        "date_max": None,
        "split_value_top10": {},
        "samples": {
            "date_parse_error": [],
            "date_window_violation": [],
            "split_label_mismatch": [],
        },
    }

    id_set: Set[str] = set()
    split_value_counter = Counter()

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fieldnames = reader.fieldnames or []
        date_col = next((c for c in date_candidates if c in fieldnames), None)
        id_col = next((c for c in id_candidates if c in fieldnames), None)
        split_col = next((c for c in split_candidates if c in fieldnames), None)

        report["date_column_used"] = date_col
        report["id_column_used"] = id_col
        report["split_column_used"] = split_col

        for i, row in enumerate(reader, start=1):
            report["rows_total"] += 1

            if id_col:
                sid = str(row.get(id_col, "")).strip()
                if sid:
                    id_set.add(sid)

            if split_col:
                raw_split = str(row.get(split_col, "")).strip()
                if raw_split:
                    split_value_counter[raw_split] += 1
                    if normalize_split_name(raw_split) != split_name:
                        report["split_label_mismatch_count"] += 1
                        if len(report["samples"]["split_label_mismatch"]) < sample_limit:
                            report["samples"]["split_label_mismatch"].append(
                                {"row": i, "sequence_id": row.get(id_col, ""), "raw_split": raw_split}
                            )

            if not date_col:
                report["date_missing_count"] += 1
                continue

            raw_date = str(row.get(date_col, "")).strip()
            parsed = parse_date_safe(raw_date)
            if parsed is None:
                if raw_date == "":
                    report["date_missing_count"] += 1
                else:
                    report["date_parse_error_count"] += 1
                    if len(report["samples"]["date_parse_error"]) < sample_limit:
                        report["samples"]["date_parse_error"].append(
                            {"row": i, "sequence_id": row.get(id_col, ""), "raw_date": raw_date}
                        )
                continue

            if report["date_min"] is None or parsed < dt.date.fromisoformat(report["date_min"]):
                report["date_min"] = parsed.isoformat()
            if report["date_max"] is None or parsed > dt.date.fromisoformat(report["date_max"]):
                report["date_max"] = parsed.isoformat()

            if not expected_window_ok(split_name, parsed, time_holdout_start, test_holdout_start):
                report["date_window_violation_count"] += 1
                if len(report["samples"]["date_window_violation"]) < sample_limit:
                    report["samples"]["date_window_violation"].append(
                        {
                            "row": i,
                            "sequence_id": row.get(id_col, ""),
                            "date": parsed.isoformat(),
                            "expected_rule": (
                                "train:<time_holdout_start"
                                if split_name == "train"
                                else "time_val:[time_holdout_start,test_holdout_start)"
                                if split_name == "time_val"
                                else "test:>=test_holdout_start"
                            ),
                        }
                    )

    report["split_value_top10"] = dict(split_value_counter.most_common(10))
    return report, id_set


def build_overlap_report(id_sets: Dict[str, Set[str]], sample_limit: int) -> dict:
    train_ids = id_sets.get("train", set())
    time_val_ids = id_sets.get("time_val", set())
    test_ids = id_sets.get("test", set())

    tt = train_ids & time_val_ids
    ttest = train_ids & test_ids
    vtest = time_val_ids & test_ids

    def sample_ids(s: Set[str]) -> list:
        return list(itertools.islice(iter(s), sample_limit))

    return {
        "train_and_time_val_overlap_count": len(tt),
        "train_and_test_overlap_count": len(ttest),
        "time_val_and_test_overlap_count": len(vtest),
        "samples": {
            "train_and_time_val": sample_ids(tt),
            "train_and_test": sample_ids(ttest),
            "time_val_and_test": sample_ids(vtest),
        },
    }


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = deep_update(cfg, parse_kv_overrides(args.override))

    exp_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})

    output_dir = exp_cfg.get("output_dir", str(paths.output_dir()))
    log_path = setup_logging(output_dir=output_dir, log_name="check_time_leakage.log")
    LOGGER.info("Log file: %s", log_path)

    time_holdout_start = dt.date.fromisoformat(str(val_cfg.get("time_holdout_start", "2023-01-01")))
    test_holdout_start = dt.date.fromisoformat(str(val_cfg.get("test_holdout_start", "2024-01-01")))
    if test_holdout_start <= time_holdout_start:
        raise ValueError("validation.test_holdout_start must be later than validation.time_holdout_start")

    files = {
        "train": args.train_file or data_cfg.get("prepared_train_tsv"),
        "time_val": args.time_val_file or data_cfg.get("prepared_valid_tsv"),
        "test": args.test_file or data_cfg.get("prepared_test_tsv"),
    }

    missing_files = [k for k, v in files.items() if not v or not os.path.exists(v)]
    if missing_files:
        raise FileNotFoundError(f"Missing split files: {missing_files}. files={files}")

    split_reports = {}
    id_sets = {}
    for split_name in ["train", "time_val", "test"]:
        LOGGER.info("Analyzing split=%s file=%s", split_name, files[split_name])
        r, ids = analyze_split(
            split_name=split_name,
            path=files[split_name],
            cfg=cfg,
            time_holdout_start=time_holdout_start,
            test_holdout_start=test_holdout_start,
            sample_limit=max(1, int(args.sample_limit)),
        )
        split_reports[split_name] = r
        id_sets[split_name] = ids

    overlap_report = build_overlap_report(id_sets=id_sets, sample_limit=max(1, int(args.sample_limit)))

    has_date_window_violation = any(
        split_reports[s]["date_window_violation_count"] > 0 for s in ["train", "time_val", "test"]
    )
    has_parse_error = any(
        split_reports[s]["date_parse_error_count"] > 0 for s in ["train", "time_val", "test"]
    )
    has_split_label_mismatch = any(
        split_reports[s]["split_label_mismatch_count"] > 0 for s in ["train", "time_val", "test"]
    )
    has_id_overlap = (
        overlap_report["train_and_time_val_overlap_count"] > 0
        or overlap_report["train_and_test_overlap_count"] > 0
        or overlap_report["time_val_and_test_overlap_count"] > 0
    )

    checks = {
        "no_date_window_violation": not has_date_window_violation,
        "no_date_parse_error": not has_parse_error,
        "no_split_label_mismatch": not has_split_label_mismatch,
        "id_sets_disjoint": not has_id_overlap,
    }

    status = "pass" if all(checks.values()) else "fail"
    summary = {
        "status": status,
        "boundaries": {
            "time_holdout_start": time_holdout_start.isoformat(),
            "test_holdout_start": test_holdout_start.isoformat(),
        },
        "rules": {
            "train": "date < time_holdout_start",
            "time_val": "time_holdout_start <= date < test_holdout_start",
            "test": "date >= test_holdout_start",
        },
        "files": files,
        "checks": checks,
        "splits": split_reports,
        "id_overlap": overlap_report,
    }

    output_file = args.output_file or os.path.join(output_dir, "time_leakage_report.json")
    save_json(summary, output_file)

    LOGGER.info(
        "Leakage check status=%s train_rows=%d time_val_rows=%d test_rows=%d report=%s",
        status,
        split_reports["train"]["rows_total"],
        split_reports["time_val"]["rows_total"],
        split_reports["test"]["rows_total"],
        output_file,
    )
    if status == "fail":
        LOGGER.warning("Leakage checks failed. details=%s", checks)
        if args.fail_on_violation:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
