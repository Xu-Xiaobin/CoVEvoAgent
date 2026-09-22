#!/usr/bin/env python
import argparse
import csv
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, Iterable, Optional


from covevoagent.models.data import (  # noqa: E402
    DEFAULT_ALLOWED_AA,
    extract_epi_isl_id,
    extract_rbd_by_coordinates,
    fallback_sequence_id_from_header,
    iter_fasta,
    iter_fasta_headers,
    normalize_sequence,
    parse_header_date,
    qc_check_sequence,
    read_header,
    read_id_file,
    resolve_column_name,
    stream_tabular_rows,
)
from covevoagent.models.train_utils import (  # noqa: E402
    deep_update,
    ensure_dir,

    parse_kv_overrides,
    save_json,
    setup_logging,
)
from covevoagent.config_loader import load_config
from covevoagent import paths


LOGGER = logging.getLogger("prepare_dataset")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare RBD dataset from Spike sequences.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", nargs="*", default=None, help="Dotted key overrides key=value")
    parser.add_argument(
        "--max_records_per_split",
        type=int,
        default=None,
        help="Optional cap for smoke test. Applies to each split independently.",
    )
    return parser.parse_args()


def _pick_map(headers, preferred, candidates, required, alias):
    return resolve_column_name(headers, preferred=preferred, candidates=candidates, required=required, field_alias=alias)


def detect_metadata_mapping(meta_path: str, cfg: dict) -> Dict[str, Optional[str]]:
    headers = read_header(meta_path)
    if not headers:
        raise ValueError(f"Empty metadata file: {meta_path}")

    data_cfg = cfg.get("data", {})
    mapping = {
        "sequence_id": _pick_map(
            headers,
            preferred=data_cfg.get("sequence_id_column"),
            candidates=["epi_isl_id", "sequence_id", "id"],
            required=True,
            alias="sequence_id",
        ),
        "date": _pick_map(
            headers,
            preferred=data_cfg.get("date_column"),
            candidates=["sample_collection_date", "collection_date", "sample_date", "date"],
            required=False,
            alias="date",
        ),
        "lineage": _pick_map(
            headers,
            preferred=data_cfg.get("lineage_column"),
            candidates=["lineage", "pango_lineage"],
            required=False,
            alias="lineage",
        ),
        "country": _pick_map(
            headers,
            preferred=data_cfg.get("region_column"),
            candidates=["country", "region", "geo_location"],
            required=False,
            alias="country_or_region",
        ),
        "region": _pick_map(
            headers,
            preferred="region",
            candidates=["region", "country"],
            required=False,
            alias="region",
        ),
        "split": _pick_map(
            headers,
            preferred=data_cfg.get("split_column"),
            candidates=["split"],
            required=False,
            alias="split",
        ),
        "protein_region": _pick_map(
            headers,
            preferred=data_cfg.get("protein_region_column"),
            candidates=["protein_region"],
            required=False,
            alias="protein_region",
        ),
    }
    return mapping


def load_selected_metadata(
    selected_ids: set[str],
    meta_paths: Iterable[str],
    cfg: dict,
) -> tuple[dict, dict]:
    """
    Returns:
      metadata_map: sequence_id -> dict(fields)
      mapping_log: per-file selected field mapping
    """
    metadata_map: Dict[str, Dict[str, str]] = {}
    mapping_log: Dict[str, Dict[str, Optional[str]]] = {}

    for meta_path in meta_paths:
        if not meta_path:
            continue
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata file not found: {meta_path}")

        mapping = detect_metadata_mapping(meta_path, cfg)
        mapping_log[meta_path] = mapping
        LOGGER.info("Metadata mapping for %s: %s", meta_path, mapping)

        id_col = mapping["sequence_id"]
        hit = 0
        scanned = 0
        for row in stream_tabular_rows(meta_path):
            scanned += 1
            sid = (row.get(id_col) or "").strip()
            if not sid or sid not in selected_ids:
                continue
            hit += 1
            slot = metadata_map.setdefault(sid, {})
            for k, col in mapping.items():
                if col is None:
                    continue
                val = row.get(col)
                if val is None:
                    continue
                val = str(val).strip()
                if not val:
                    continue
                # Keep first non-empty value for stable behavior.
                slot.setdefault(k, val)

        LOGGER.info(
            "Loaded metadata from %s: scanned=%s matched_selected_ids=%s",
            meta_path,
            scanned,
            hit,
        )

    return metadata_map, mapping_log


def collect_train_ids_from_fasta(train_fasta: str, max_records: Optional[int]) -> set[str]:
    ids = set()
    for i, header in enumerate(iter_fasta_headers(train_fasta), start=1):
        sid = extract_epi_isl_id(header) or fallback_sequence_id_from_header(header)
        ids.add(sid)
        if max_records is not None and i >= max_records:
            break
    return ids


def open_split_writers(paths: dict):
    writers = {}
    handles = {}
    fieldnames = [
        "sequence_id",
        "sequence",
        "collection_date",
        "lineage",
        "country",
        "region",
        "split",
        "protein_region",
        "source_file",
    ]
    for split, path in paths.items():
        ensure_dir(os.path.dirname(path))
        f = open(path, "w", encoding="utf-8", newline="")
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        writers[split] = w
        handles[split] = f
    return writers, handles


def close_handles(handles: dict):
    for f in handles.values():
        f.close()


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


def prepare_from_tabular(cfg: dict, max_records_per_split: Optional[int]) -> None:
    data_cfg = cfg.get("data", {})
    qc_cfg = cfg.get("qc", {})

    train_table = data_cfg.get("train_file")
    if not train_table or not os.path.exists(train_table):
        raise FileNotFoundError(f"data.train_file not found: {train_table}")

    output_paths = {
        "train": data_cfg.get("prepared_train_tsv"),
        "time_val": data_cfg.get("prepared_valid_tsv"),
        "test": data_cfg.get("prepared_test_tsv"),
    }
    for key, path in output_paths.items():
        if not path:
            raise ValueError(f"Missing output path for {key}")

    writers, handles = open_split_writers(output_paths)

    headers = read_header(train_table)
    seq_col = _pick_map(
        headers,
        preferred=data_cfg.get("sequence_column"),
        candidates=["sequence", "seq", "protein_sequence", "aa_sequence"],
        required=True,
        alias="sequence",
    )
    sid_col = _pick_map(
        headers,
        preferred=data_cfg.get("sequence_id_column"),
        candidates=["sequence_id", "epi_isl_id", "id"],
        required=False,
        alias="sequence_id",
    )
    date_col = _pick_map(
        headers,
        preferred=data_cfg.get("date_column"),
        candidates=["sample_collection_date", "collection_date", "sample_date", "date"],
        required=False,
        alias="date",
    )
    lineage_col = _pick_map(
        headers,
        preferred=data_cfg.get("lineage_column"),
        candidates=["lineage", "pango_lineage"],
        required=False,
        alias="lineage",
    )
    country_col = _pick_map(
        headers,
        preferred=data_cfg.get("region_column"),
        candidates=["country", "region"],
        required=False,
        alias="country",
    )
    region_col = _pick_map(
        headers,
        preferred="region",
        candidates=["region", "country"],
        required=False,
        alias="region",
    )
    split_col = _pick_map(
        headers,
        preferred=data_cfg.get("split_column"),
        candidates=["split"],
        required=False,
        alias="split",
    )

    LOGGER.info(
        "Tabular mode field mapping: sequence=%s sequence_id=%s date=%s lineage=%s country=%s region=%s split=%s",
        seq_col,
        sid_col,
        date_col,
        lineage_col,
        country_col,
        region_col,
        split_col,
    )

    allowed_aa = set(str(qc_cfg.get("allowed_aa", "")) or "") or DEFAULT_ALLOWED_AA
    max_x_fraction = float(qc_cfg.get("max_x_fraction", 1.0))
    min_length = int(qc_cfg.get("min_length", 0))
    max_length = int(qc_cfg.get("max_length", 10_000))
    deduplicate = bool(qc_cfg.get("deduplicate", True))
    deduplicate_by = str(qc_cfg.get("deduplicate_by", "sequence")).lower()

    already_rbd = bool(data_cfg.get("already_rbd", False))
    enable_extract = bool(data_cfg.get("enable_spike_to_rbd_extraction", False))
    rbd_start = int(data_cfg.get("rbd_start_1based", 319))
    rbd_end = int(data_cfg.get("rbd_end_1based", 541))
    region_target = str(data_cfg.get("region_target", "RBD"))

    seen_seq = set()
    seen_id = set()
    split_counts = Counter()
    split_write_cap = defaultdict(int)
    drop_reasons = Counter()
    counters = Counter()

    for idx, row in enumerate(stream_tabular_rows(train_table), start=1):
        counters["seen_records"] += 1
        sid = (row.get(sid_col) or "").strip() if sid_col else f"row_{idx}"
        seq = normalize_sequence(row.get(seq_col) or "")
        if not seq:
            drop_reasons["empty_sequence"] += 1
            continue

        if not already_rbd and enable_extract:
            rbd_seq = extract_rbd_by_coordinates(seq, rbd_start, rbd_end)
            if rbd_seq is None:
                drop_reasons["rbd_extraction_failed_too_short"] += 1
                continue
            seq = rbd_seq

        qc = qc_check_sequence(
            sequence=seq,
            allowed_aa=allowed_aa,
            max_x_fraction=max_x_fraction,
            min_length=min_length,
            max_length=max_length,
        )
        if not qc.passed:
            drop_reasons[qc.reason] += 1
            continue

        if deduplicate:
            if deduplicate_by in {"sequence", "seq"}:
                if seq in seen_seq:
                    drop_reasons["dedup_sequence"] += 1
                    continue
                seen_seq.add(seq)
            elif deduplicate_by in {"sequence_id", "id"}:
                if sid in seen_id:
                    drop_reasons["dedup_sequence_id"] += 1
                    continue
                seen_id.add(sid)
            elif deduplicate_by != "none":
                if sid in seen_id:
                    drop_reasons["dedup_sequence_id"] += 1
                    continue
                if seq in seen_seq:
                    drop_reasons["dedup_sequence"] += 1
                    continue
                seen_id.add(sid)
                seen_seq.add(seq)

        split_name = normalize_split_name(row.get(split_col, "")) if split_col else "train"
        if split_name not in writers:
            split_name = "train"
        if max_records_per_split is not None and split_write_cap[split_name] >= max_records_per_split:
            drop_reasons[f"split_cap_{split_name}"] += 1
            continue

        writers[split_name].writerow(
            {
                "sequence_id": sid,
                "sequence": seq,
                "collection_date": (row.get(date_col) or "").strip() if date_col else "",
                "lineage": (row.get(lineage_col) or "").strip() if lineage_col else "",
                "country": (row.get(country_col) or "").strip() if country_col else "",
                "region": (row.get(region_col) or "").strip() if region_col else "",
                "split": split_name,
                "protein_region": region_target,
                "source_file": os.path.basename(train_table),
            }
        )
        split_counts[split_name] += 1
        split_write_cap[split_name] += 1
        counters["written_records"] += 1

    close_handles(handles)

    report = {
        "mode": "tabular",
        "input": {"train_table": train_table},
        "field_mapping": {
            "sequence": seq_col,
            "sequence_id": sid_col,
            "date": date_col,
            "lineage": lineage_col,
            "country": country_col,
            "region": region_col,
            "split": split_col,
        },
        "split_counts": dict(split_counts),
        "drop_reasons": dict(drop_reasons),
        "counters": dict(counters),
    }
    report_path = os.path.join(str(paths.output_dir()), "prepare_dataset_report.json")
    save_json(report, report_path)
    LOGGER.info("Tabular preparation done. split_counts=%s report=%s", dict(split_counts), report_path)


def prepare_main(cfg: dict, max_records_per_split: Optional[int]) -> None:
    data_cfg = cfg.get("data", {})
    qc_cfg = cfg.get("qc", {})
    file_type = str(data_cfg.get("file_type", "fasta")).lower()

    if file_type in {"csv", "tsv"}:
        prepare_from_tabular(cfg, max_records_per_split=max_records_per_split)
        return

    train_fasta = data_cfg.get("train_file")
    if not train_fasta or not os.path.exists(train_fasta):
        raise FileNotFoundError(f"data.train_file not found: {train_fasta}")

    all_sequences_fasta = data_cfg.get("all_sequences_fasta")
    if all_sequences_fasta and not os.path.exists(all_sequences_fasta):
        raise FileNotFoundError(f"data.all_sequences_fasta not found: {all_sequences_fasta}")

    prepared_train_tsv = data_cfg.get("prepared_train_tsv")
    prepared_valid_tsv = data_cfg.get("prepared_valid_tsv")
    prepared_test_tsv = data_cfg.get("prepared_test_tsv")
    if not prepared_train_tsv or not prepared_valid_tsv or not prepared_test_tsv:
        raise ValueError("prepared_train_tsv/prepared_valid_tsv/prepared_test_tsv are required.")

    id_read_limit = None
    if max_records_per_split is not None:
        # Smoke mode: don't load million-level ID sets when only a tiny sample is requested.
        id_read_limit = max_records_per_split * 50
        LOGGER.info("Smoke mode detected: limit loading split IDs to first %d lines per file.", id_read_limit)

    valid_ids = read_id_file(data_cfg.get("valid_ids_file"), max_lines=id_read_limit)
    test_ids = read_id_file(data_cfg.get("test_ids_file"), max_lines=id_read_limit)
    use_train_ids_for_routing = bool(data_cfg.get("use_train_ids_file_for_routing", False))
    train_ids_from_file = (
        read_id_file(data_cfg.get("train_ids_file"), max_lines=id_read_limit) if use_train_ids_for_routing else set()
    )

    LOGGER.info(
        "Loaded split IDs: train_ids_file_loaded=%d valid_ids=%d test_ids=%d",
        len(train_ids_from_file),
        len(valid_ids),
        len(test_ids),
    )

    LOGGER.info("Scanning train FASTA headers to collect sequence IDs...")
    train_ids_observed = collect_train_ids_from_fasta(train_fasta, max_records=max_records_per_split)
    LOGGER.info("Collected %d sequence IDs from train FASTA", len(train_ids_observed))

    selected_ids = set(train_ids_observed) | set(valid_ids) | set(test_ids)
    LOGGER.info("Total selected IDs for metadata join: %d", len(selected_ids))

    metadata_paths = [
        data_cfg.get("metadata_file"),
        data_cfg.get("clean_sequence_metadata_file"),
    ]
    smoke_skip_metadata_scan = bool(data_cfg.get("smoke_skip_metadata_scan", True))
    if max_records_per_split is not None and smoke_skip_metadata_scan:
        LOGGER.info("Smoke mode: skip full metadata scan and use FASTA/header fallback metadata only.")
        metadata_map, mapping_log = {}, {"mode": {"smoke_skip_metadata_scan": True}}
    else:
        metadata_map, mapping_log = load_selected_metadata(selected_ids=selected_ids, meta_paths=metadata_paths, cfg=cfg)

    output_paths = {
        "train": prepared_train_tsv,
        "time_val": prepared_valid_tsv,
        "test": prepared_test_tsv,
    }
    writers, handles = open_split_writers(output_paths)

    allowed_aa = set(str(qc_cfg.get("allowed_aa", "")) or "")
    if not allowed_aa:
        allowed_aa = DEFAULT_ALLOWED_AA

    max_x_fraction = float(qc_cfg.get("max_x_fraction", 1.0))
    min_length = int(qc_cfg.get("min_length", 0))
    max_length = int(qc_cfg.get("max_length", 10_000))
    deduplicate = bool(qc_cfg.get("deduplicate", True))
    deduplicate_by = str(qc_cfg.get("deduplicate_by", "sequence")).lower()

    already_rbd = bool(data_cfg.get("already_rbd", False))
    enable_extract = bool(data_cfg.get("enable_spike_to_rbd_extraction", False))
    rbd_start = int(data_cfg.get("rbd_start_1based", 319))
    rbd_end = int(data_cfg.get("rbd_end_1based", 541))

    region_target = str(data_cfg.get("region_target", "RBD"))

    dedup_seen_seq = set()
    dedup_seen_id = set()
    split_counts = Counter()
    split_write_cap = defaultdict(int)

    report = {
        "input": {
            "train_fasta": train_fasta,
            "all_sequences_fasta": all_sequences_fasta,
            "metadata_paths": [p for p in metadata_paths if p],
        },
        "field_mapping": mapping_log,
        "counters": Counter(),
        "drop_reasons": Counter(),
        "split_counts": split_counts,
        "lineage_top20": {},
        "date_range": {},
        "missing_ids": {
            "valid_ids_not_found_in_all_sequences_fasta": 0,
            "test_ids_not_found_in_all_sequences_fasta": 0,
        },
    }

    lineage_counter = Counter()
    date_min = None
    date_max = None

    found_valid_ids = set()
    found_test_ids = set()

    def choose_split(sid: str, default_split: str, allow_id_route: bool = False) -> Optional[str]:
        if allow_id_route:
            if sid in valid_ids:
                return "time_val"
            if sid in test_ids:
                return "test"
            if train_ids_from_file and sid in train_ids_from_file:
                return "train"
            return None
        return default_split

    def write_one_record(sequence_id: str, raw_seq: str, split_name: str, source_file: str, header: str):
        nonlocal date_min, date_max
        report["counters"]["seen_records"] += 1

        seq = normalize_sequence(raw_seq)
        if not seq:
            report["drop_reasons"]["empty_sequence"] += 1
            return

        if not already_rbd and enable_extract:
            rbd_seq = extract_rbd_by_coordinates(seq, rbd_start, rbd_end)
            if rbd_seq is None:
                report["drop_reasons"]["rbd_extraction_failed_too_short"] += 1
                return
            seq = rbd_seq

        qc = qc_check_sequence(
            sequence=seq,
            allowed_aa=allowed_aa,
            max_x_fraction=max_x_fraction,
            min_length=min_length,
            max_length=max_length,
        )
        if not qc.passed:
            report["drop_reasons"][qc.reason] += 1
            return

        if deduplicate:
            if deduplicate_by in {"sequence_id", "sequence_id_only", "id"}:
                if sequence_id in dedup_seen_id:
                    report["drop_reasons"]["dedup_sequence_id"] += 1
                    return
                dedup_seen_id.add(sequence_id)
            elif deduplicate_by in {"sequence", "seq"}:
                if seq in dedup_seen_seq:
                    report["drop_reasons"]["dedup_sequence"] += 1
                    return
                dedup_seen_seq.add(seq)
            elif deduplicate_by == "none":
                pass
            else:
                # both
                if sequence_id in dedup_seen_id:
                    report["drop_reasons"]["dedup_sequence_id"] += 1
                    return
                if seq in dedup_seen_seq:
                    report["drop_reasons"]["dedup_sequence"] += 1
                    return
                dedup_seen_id.add(sequence_id)
                dedup_seen_seq.add(seq)

        if max_records_per_split is not None and split_write_cap[split_name] >= max_records_per_split:
            report["drop_reasons"][f"split_cap_{split_name}"] += 1
            return

        meta = metadata_map.get(sequence_id, {})
        collection_date = meta.get("date") or parse_header_date(header) or ""
        lineage = meta.get("lineage", "")
        country = meta.get("country", "")
        region = meta.get("region", "")

        if collection_date:
            if date_min is None or collection_date < date_min:
                date_min = collection_date
            if date_max is None or collection_date > date_max:
                date_max = collection_date

        if lineage:
            lineage_counter[lineage] += 1

        row = {
            "sequence_id": sequence_id,
            "sequence": seq,
            "collection_date": collection_date,
            "lineage": lineage,
            "country": country,
            "region": region,
            "split": split_name,
            "protein_region": region_target,
            "source_file": os.path.basename(source_file),
        }
        writers[split_name].writerow(row)
        split_counts[split_name] += 1
        split_write_cap[split_name] += 1
        report["counters"]["written_records"] += 1

    LOGGER.info("Writing train split from %s", train_fasta)
    for header, seq in iter_fasta(train_fasta):
        if max_records_per_split is not None and split_write_cap["train"] >= max_records_per_split:
            LOGGER.info("Reached train split cap=%d, stop reading train FASTA.", max_records_per_split)
            break
        sid = extract_epi_isl_id(header) or fallback_sequence_id_from_header(header)
        if sid in valid_ids or sid in test_ids:
            # Guard against accidental leakage from mislabeled FASTA.
            report["drop_reasons"]["train_source_id_in_valid_or_test"] += 1
            continue
        write_one_record(sid, seq, split_name="train", source_file=train_fasta, header=header)

    if all_sequences_fasta:
        LOGGER.info("Writing time_val/test splits from %s", all_sequences_fasta)
        for header, seq in iter_fasta(all_sequences_fasta):
            if (
                max_records_per_split is not None
                and split_write_cap["time_val"] >= max_records_per_split
                and split_write_cap["test"] >= max_records_per_split
            ):
                LOGGER.info(
                    "Reached caps for both time_val/test=%d, stop reading all_sequences FASTA.",
                    max_records_per_split,
                )
                break
            sid = extract_epi_isl_id(header) or fallback_sequence_id_from_header(header)
            route = choose_split(sid, default_split="", allow_id_route=True)
            if route is None:
                continue
            if route == "train":
                # Do not add additional train records from full FASTA in evaluation mode.
                continue
            if route == "time_val":
                found_valid_ids.add(sid)
            elif route == "test":
                found_test_ids.add(sid)
            write_one_record(sid, seq, split_name=route, source_file=all_sequences_fasta, header=header)
    else:
        LOGGER.warning(
            "data.all_sequences_fasta is not provided. "
            "time_val/test splits may remain empty unless IDs exist in train FASTA."
        )

    close_handles(handles)

    report["missing_ids"]["valid_ids_not_found_in_all_sequences_fasta"] = max(0, len(valid_ids - found_valid_ids))
    report["missing_ids"]["test_ids_not_found_in_all_sequences_fasta"] = max(0, len(test_ids - found_test_ids))
    report["split_counts"] = dict(split_counts)
    report["drop_reasons"] = dict(report["drop_reasons"])
    report["counters"] = dict(report["counters"])
    report["lineage_top20"] = dict(lineage_counter.most_common(20))
    report["date_range"] = {"min": date_min, "max": date_max}

    report_path = os.path.join(str(paths.output_dir()), "prepare_dataset_report.json")
    save_json(report, report_path)

    LOGGER.info("Prepared files:")
    for split, p in output_paths.items():
        LOGGER.info("  %s -> %s", split, p)
    LOGGER.info("Summary: %s", json.dumps(report["split_counts"], ensure_ascii=False))
    LOGGER.info("Report: %s", report_path)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    overrides = parse_kv_overrides(args.override)
    cfg = deep_update(cfg, overrides)

    log_path = setup_logging(output_dir=str(paths.output_dir()), log_name="prepare_dataset.log")
    LOGGER.info("Config=%s", args.config)
    if overrides:
        LOGGER.info("Overrides=%s", overrides)
    LOGGER.info("Log file=%s", log_path)

    prepare_main(cfg, max_records_per_split=args.max_records_per_split)


if __name__ == "__main__":
    main()
