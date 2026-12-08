#!/usr/bin/env python
import argparse
import csv
import difflib
import json
import logging
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, Iterable, Optional


from covevoagent.models.data import (  # noqa: E402
    DEFAULT_ALLOWED_AA,
    extract_epi_isl_id,
    fallback_sequence_id_from_header,
    iter_fasta,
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

LOGGER = logging.getLogger("prepare_rbd_aligned")

DEFAULT_REFERENCE_SPIKE_ID = "EPI_ISL_402124"
DEFAULT_SUSPICIOUS_PREFIXES = {"PTE", "TES", "IVR"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare aligned RBD datasets from one unified full-length Spike FASTA "
            "using ID routing and metadata join."
        )
    )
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
    }
    return mapping


def load_selected_metadata(
    selected_ids: set[str],
    meta_paths: Iterable[str],
    cfg: dict,
) -> tuple[dict, dict]:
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
        scanned = 0
        matched = 0

        for row in stream_tabular_rows(meta_path):
            scanned += 1
            sid = (row.get(id_col) or "").strip()
            if not sid or sid not in selected_ids:
                continue

            matched += 1
            slot = metadata_map.setdefault(sid, {})
            for k, col in mapping.items():
                if not col:
                    continue
                val = row.get(col)
                if val is None:
                    continue
                val = str(val).strip()
                if not val:
                    continue
                slot.setdefault(k, val)

        LOGGER.info(
            "Loaded metadata from %s: scanned=%d matched_selected_ids=%d",
            meta_path,
            scanned,
            matched,
        )

    return metadata_map, mapping_log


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
        "extraction_method",
        "rbd_start_ref",
        "rbd_end_ref",
        "rbd_length",
        "rbd_x_ratio",
        "rbd_prefix_3aa",
        "rbd_suffix_3aa",
        "mapping_complete",
        "num_gaps_in_ref_window",
        "num_insertions_in_ref_window",
        "requires_alignment",
        "extraction_status",
        "failure_reason",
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


def normalize_bool(v: bool) -> str:
    return "true" if v else "false"


def normalize_spike_sequence(raw_seq: str) -> str:
    seq = normalize_sequence(raw_seq)
    # Strip terminal stop codon(s), keep internal symbols for downstream QC.
    while seq.endswith("*"):
        seq = seq[:-1]
    return seq


def x_ratio(seq: str) -> float:
    if not seq:
        return 0.0
    return seq.count("X") / len(seq)


def prefix3(seq: str) -> str:
    return seq[:3] if len(seq) >= 3 else seq


def suffix3(seq: str) -> str:
    return seq[-3:] if len(seq) >= 3 else seq


def read_reference_from_fasta(path: str, preferred_id: Optional[str]) -> tuple[str, str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Reference FASTA not found: {path}")

    fallback_header = None
    fallback_seq = None

    for header, seq in iter_fasta(path):
        sid = extract_epi_isl_id(header) or fallback_sequence_id_from_header(header)
        seq_norm = normalize_spike_sequence(seq)

        if fallback_header is None and seq_norm:
            fallback_header = header
            fallback_seq = seq_norm

        if preferred_id and sid == preferred_id and seq_norm:
            return sid, seq_norm

    if fallback_seq is None:
        raise ValueError(f"No sequence found in FASTA: {path}")

    sid = extract_epi_isl_id(fallback_header or "") or fallback_sequence_id_from_header(fallback_header or "reference")
    LOGGER.warning(
        "Preferred reference_id=%s not found in %s. Fallback to first sequence id=%s",
        preferred_id,
        path,
        sid,
    )
    return sid, fallback_seq


def load_reference_spike_sequence(cfg: dict, full_spike_fasta: str) -> tuple[str, str]:
    data_cfg = cfg.get("data", {})

    reference_inline = data_cfg.get("reference_spike_sequence")
    if reference_inline:
        ref_seq = normalize_spike_sequence(str(reference_inline))
        if not ref_seq:
            raise ValueError("data.reference_spike_sequence is empty after normalization")
        return "inline_reference", ref_seq

    reference_fasta = data_cfg.get("reference_spike_fasta") or full_spike_fasta
    reference_id = str(data_cfg.get("reference_spike_id", DEFAULT_REFERENCE_SPIKE_ID))
    return read_reference_from_fasta(reference_fasta, preferred_id=reference_id)


def compute_identity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    match = 0
    denom = 0
    for i in range(n):
        ai = a[i]
        bi = b[i]
        if ai == "X" or bi == "X":
            continue
        denom += 1
        if ai == bi:
            match += 1
    if denom == 0:
        return 0.0
    return match / denom


def simple_slice_extract(
    seq: str,
    rbd_start: int,
    rbd_end: int,
    extraction_method: str = "simple_slice",
) -> dict:
    target_len = rbd_end - rbd_start + 1

    if len(seq) < rbd_end:
        return {
            "sequence": "",
            "extraction_method": extraction_method,
            "mapping_complete": False,
            "num_gaps_in_ref_window": target_len,
            "num_insertions_in_ref_window": 0,
            "extraction_status": "failed",
            "failure_reason": "too_short_for_simple_slice",
        }

    rbd_seq = seq[rbd_start - 1 : rbd_end]
    return {
        "sequence": rbd_seq,
        "extraction_method": extraction_method,
        "mapping_complete": True,
        "num_gaps_in_ref_window": 0,
        "num_insertions_in_ref_window": 0,
        "extraction_status": "ok",
        "failure_reason": "",
    }


def pairwise_aligned_extract(
    seq: str,
    ref_seq: str,
    rbd_start: int,
    rbd_end: int,
    ref_flank: int,
    query_flank: int,
) -> dict:
    target_len = rbd_end - rbd_start + 1
    if not seq:
        return {
            "sequence": "",
            "extraction_method": "pairwise_aligned",
            "mapping_complete": False,
            "num_gaps_in_ref_window": target_len,
            "num_insertions_in_ref_window": 0,
            "extraction_status": "failed",
            "failure_reason": "empty_sequence",
        }

    ref_left = max(1, rbd_start - ref_flank)
    ref_right = min(len(ref_seq), rbd_end + ref_flank)

    # Query window centered by reference coordinates. Wide enough for moderate indel shift.
    query_left = max(1, rbd_start - query_flank)
    query_right = min(len(seq), rbd_end + query_flank)

    ref_window = ref_seq[ref_left - 1 : ref_right]
    query_window = seq[query_left - 1 : query_right]

    if not ref_window or not query_window:
        return {
            "sequence": "",
            "extraction_method": "pairwise_aligned",
            "mapping_complete": False,
            "num_gaps_in_ref_window": target_len,
            "num_insertions_in_ref_window": 0,
            "extraction_status": "failed",
            "failure_reason": "empty_alignment_window",
        }

    sm = difflib.SequenceMatcher(a=ref_window, b=query_window, autojunk=False)
    opcodes = sm.get_opcodes()

    ref_to_query: Dict[int, int] = {}
    insertions_in_ref_window = 0

    for tag, i1, i2, j1, j2 in opcodes:
        ref_block_start = ref_left + i1
        ref_block_end = ref_left + i2 - 1

        if tag == "equal":
            for k in range(i2 - i1):
                ref_pos = ref_left + i1 + k
                query_pos = query_left + j1 + k
                ref_to_query[ref_pos] = query_pos
            continue

        if tag == "replace":
            overlap = min(i2 - i1, j2 - j1)
            for k in range(overlap):
                ref_pos = ref_left + i1 + k
                query_pos = query_left + j1 + k
                ref_to_query[ref_pos] = query_pos

            extra_query = max(0, (j2 - j1) - (i2 - i1))
            if extra_query > 0 and not (ref_block_end < rbd_start or ref_block_start > rbd_end):
                insertions_in_ref_window += extra_query
            continue

        if tag == "insert":
            # Insertion in query relative to reference at boundary ref_left + i1
            anchor_ref_pos = ref_left + i1
            if rbd_start <= anchor_ref_pos <= rbd_end:
                insertions_in_ref_window += (j2 - j1)
            continue

        # tag == "delete": handled implicitly as missing mapping.

    out_chars = []
    gaps = 0
    for ref_pos in range(rbd_start, rbd_end + 1):
        query_pos = ref_to_query.get(ref_pos)
        if query_pos is None or query_pos < 1 or query_pos > len(seq):
            gaps += 1
            continue
        out_chars.append(seq[query_pos - 1])

    rbd_seq = "".join(out_chars)
    mapping_complete = gaps == 0 and len(rbd_seq) == target_len

    status = "ok"
    failure = ""
    if not rbd_seq:
        status = "failed"
        failure = "pairwise_no_mapped_residue"
    elif not mapping_complete:
        status = "partial"
        failure = "mapping_incomplete"

    return {
        "sequence": rbd_seq,
        "extraction_method": "pairwise_aligned",
        "mapping_complete": mapping_complete,
        "num_gaps_in_ref_window": gaps,
        "num_insertions_in_ref_window": insertions_in_ref_window,
        "extraction_status": status,
        "failure_reason": failure,
    }


def extract_rbd(
    seq: str,
    ref_seq: str,
    rbd_start: int,
    rbd_end: int,
    extraction_mode: str,
    suspicious_prefixes: set[str],
    simple_identity_threshold: float,
    ref_flank: int,
    query_flank: int,
) -> dict:
    ref_rbd = ref_seq[rbd_start - 1 : rbd_end]
    simple = simple_slice_extract(seq=seq, rbd_start=rbd_start, rbd_end=rbd_end, extraction_method="simple_slice")

    if extraction_mode == "simple_slice":
        simple["requires_alignment"] = False
        return simple

    # Decide whether we need alignment in hybrid mode.
    need_alignment = False
    if simple["extraction_status"] != "ok":
        need_alignment = True
    else:
        simple_seq = simple["sequence"]
        pid = compute_identity(simple_seq, ref_rbd)
        if prefix3(simple_seq) in suspicious_prefixes:
            need_alignment = True
        if pid < simple_identity_threshold:
            need_alignment = True

    if extraction_mode == "pairwise_aligned":
        need_alignment = True

    if extraction_mode == "nextclade":
        # Placeholder for future Nextclade integration.
        return {
            "sequence": "",
            "extraction_method": "nextclade",
            "mapping_complete": False,
            "num_gaps_in_ref_window": (rbd_end - rbd_start + 1),
            "num_insertions_in_ref_window": 0,
            "extraction_status": "failed",
            "failure_reason": "nextclade_mode_not_implemented",
            "requires_alignment": True,
        }

    if not need_alignment:
        simple["requires_alignment"] = False
        return simple

    aligned = pairwise_aligned_extract(
        seq=seq,
        ref_seq=ref_seq,
        rbd_start=rbd_start,
        rbd_end=rbd_end,
        ref_flank=ref_flank,
        query_flank=query_flank,
    )
    aligned["requires_alignment"] = True
    return aligned


def route_split(
    sid: str,
    train_ids: set[str],
    valid_ids: set[str],
    test_ids: set[str],
) -> Optional[str]:
    if sid in test_ids:
        return "test"
    if sid in valid_ids:
        return "time_val"
    if sid in train_ids:
        return "train"
    return None


def prepare_main(cfg: dict, max_records_per_split: Optional[int]) -> None:
    data_cfg = cfg.get("data", {})
    qc_cfg = cfg.get("qc", {})

    # A) Unified input source enforcement.
    full_spike_fasta = data_cfg.get("full_spike_fasta") or data_cfg.get("all_sequences_fasta") or data_cfg.get("train_file")
    if not full_spike_fasta or not os.path.exists(full_spike_fasta):
        raise FileNotFoundError(
            "Aligned mode requires one unified full-length Spike FASTA. "
            "Set data.full_spike_fasta or data.all_sequences_fasta (or train_file as fallback)."
        )

    prepared_train_tsv = data_cfg.get("prepared_train_tsv")
    prepared_valid_tsv = data_cfg.get("prepared_valid_tsv")
    prepared_test_tsv = data_cfg.get("prepared_test_tsv")
    if not prepared_train_tsv or not prepared_valid_tsv or not prepared_test_tsv:
        raise ValueError("prepared_train_tsv/prepared_valid_tsv/prepared_test_tsv are required.")

    train_ids_file = data_cfg.get("train_ids_file")
    valid_ids_file = data_cfg.get("valid_ids_file")
    test_ids_file = data_cfg.get("test_ids_file")
    balanced_ids_file = data_cfg.get("balanced_ids_file")

    if not train_ids_file or not valid_ids_file or not test_ids_file:
        raise ValueError("train_ids_file/valid_ids_file/test_ids_file are required in aligned unified mode.")

    id_read_limit = None
    if max_records_per_split is not None:
        id_read_limit = max_records_per_split * 200
        LOGGER.info("Smoke mode detected: limit loading split IDs to first %d lines per file.", id_read_limit)

    train_ids_all = read_id_file(train_ids_file, max_lines=id_read_limit)
    valid_ids = read_id_file(valid_ids_file, max_lines=id_read_limit)
    test_ids = read_id_file(test_ids_file, max_lines=id_read_limit)
    balanced_ids = read_id_file(balanced_ids_file, max_lines=id_read_limit) if balanced_ids_file else set()

    if balanced_ids:
        train_ids = train_ids_all & balanced_ids
        if not train_ids:
            LOGGER.warning(
                "Intersection(train_ids, balanced_ids)=0. Fallback to balanced_ids only as train route set."
            )
            train_ids = set(balanced_ids)
        train_source_strategy = "intersection(train_ids, balanced_ids)"
    else:
        train_ids = train_ids_all
        train_source_strategy = "train_ids"

    LOGGER.info(
        "Route ID sizes: train=%d (strategy=%s) valid=%d test=%d balanced=%d",
        len(train_ids),
        train_source_strategy,
        len(valid_ids),
        len(test_ids),
        len(balanced_ids),
    )

    selected_ids = set(train_ids) | set(valid_ids) | set(test_ids)
    LOGGER.info("Selected IDs for routing+metadata: %d", len(selected_ids))

    metadata_paths = [
        data_cfg.get("clean_sequence_metadata_file"),
        data_cfg.get("metadata_file"),
    ]
    use_only_primary_metadata = bool(data_cfg.get("use_only_primary_metadata", False))
    if use_only_primary_metadata:
        metadata_paths = metadata_paths[:1]
    metadata_map, mapping_log = load_selected_metadata(selected_ids=selected_ids, meta_paths=metadata_paths, cfg=cfg)

    ref_id, ref_seq = load_reference_spike_sequence(cfg=cfg, full_spike_fasta=full_spike_fasta)
    LOGGER.info("Reference sequence loaded: id=%s length=%d", ref_id, len(ref_seq))

    # B) Unified coordinate system.
    rbd_start = int(data_cfg.get("rbd_start_1based", 319))
    rbd_end = int(data_cfg.get("rbd_end_1based", 541))
    if rbd_start != 319 or rbd_end != 541:
        LOGGER.warning(
            "Configured RBD coordinates are %d-%d (expected default Wuhan-Hu-1 coordinates 319-541).",
            rbd_start,
            rbd_end,
        )

    region_target = str(data_cfg.get("region_target", "RBD"))

    extraction_mode = str(data_cfg.get("extraction_mode", "hybrid")).strip().lower()
    if extraction_mode not in {"simple_slice", "pairwise_aligned", "hybrid", "nextclade"}:
        raise ValueError(
            "data.extraction_mode must be one of: simple_slice, pairwise_aligned, hybrid, nextclade"
        )

    suspicious_prefixes_cfg = data_cfg.get("alignment_suspicious_prefixes", sorted(DEFAULT_SUSPICIOUS_PREFIXES))
    suspicious_prefixes = {str(x).strip().upper() for x in suspicious_prefixes_cfg if str(x).strip()}
    if not suspicious_prefixes:
        suspicious_prefixes = set(DEFAULT_SUSPICIOUS_PREFIXES)

    simple_identity_threshold = float(data_cfg.get("alignment_simple_identity_threshold", 0.60))
    ref_flank = int(data_cfg.get("pairwise_ref_flank", 250))
    query_flank = int(data_cfg.get("pairwise_query_flank", 450))

    allowed_aa = set(str(qc_cfg.get("allowed_aa", "")) or "") or DEFAULT_ALLOWED_AA
    max_x_fraction = float(qc_cfg.get("max_x_fraction", 1.0))
    min_length = int(qc_cfg.get("min_length", 0))
    max_length = int(qc_cfg.get("max_length", 10_000))
    deduplicate = bool(qc_cfg.get("deduplicate", True))
    deduplicate_by = str(qc_cfg.get("deduplicate_by", "sequence")).lower()
    require_mapping_complete = bool(qc_cfg.get("require_mapping_complete", False))

    output_paths = {
        "train": prepared_train_tsv,
        "time_val": prepared_valid_tsv,
        "test": prepared_test_tsv,
    }
    writers, handles = open_split_writers(output_paths)

    report = {
        "mode": "aligned_unified",
        "input": {
            "full_spike_fasta": full_spike_fasta,
            "metadata_paths": [p for p in metadata_paths if p],
            "train_ids_file": train_ids_file,
            "valid_ids_file": valid_ids_file,
            "test_ids_file": test_ids_file,
            "balanced_ids_file": balanced_ids_file,
            "train_source_strategy": train_source_strategy,
        },
        "field_mapping": mapping_log,
        "reference": {
            "reference_id": ref_id,
            "reference_length": len(ref_seq),
            "rbd_start_ref": rbd_start,
            "rbd_end_ref": rbd_end,
        },
        "extraction": {
            "extraction_mode": extraction_mode,
            "suspicious_prefixes": sorted(suspicious_prefixes),
            "alignment_simple_identity_threshold": simple_identity_threshold,
            "pairwise_ref_flank": ref_flank,
            "pairwise_query_flank": query_flank,
            "require_mapping_complete": require_mapping_complete,
        },
        "counters": Counter(),
        "drop_reasons": Counter(),
        "split_counts": Counter(),
        "lineage_top20_by_split": defaultdict(Counter),
        "prefix_top20_by_split": defaultdict(Counter),
        "suffix_top20_by_split": defaultdict(Counter),
        "motif_qc": {
            "suspicious_prefix_counts_by_split": defaultdict(Counter),
            "suspicious_prefix_examples_by_split": defaultdict(list),
        },
        "date_range_by_split": {"train": {"min": None, "max": None}, "time_val": {"min": None, "max": None}, "test": {"min": None, "max": None}},
        "missing_ids": {
            "train_ids_not_found_in_full_spike_fasta": 0,
            "valid_ids_not_found_in_full_spike_fasta": 0,
            "test_ids_not_found_in_full_spike_fasta": 0,
        },
    }

    seen_seq = set()
    seen_id = set()
    split_write_cap = defaultdict(int)

    found_train_ids = set()
    found_valid_ids = set()
    found_test_ids = set()

    def update_date_range(split_name: str, collection_date: str):
        if not collection_date:
            return
        d = report["date_range_by_split"][split_name]
        if d["min"] is None or collection_date < d["min"]:
            d["min"] = collection_date
        if d["max"] is None or collection_date > d["max"]:
            d["max"] = collection_date

    LOGGER.info("Start scanning unified full Spike FASTA: %s", full_spike_fasta)

    for header, raw_seq in iter_fasta(full_spike_fasta):
        if max_records_per_split is not None:
            if (
                split_write_cap["train"] >= max_records_per_split
                and split_write_cap["time_val"] >= max_records_per_split
                and split_write_cap["test"] >= max_records_per_split
            ):
                LOGGER.info(
                    "Reached split caps train/time_val/test=%d, stop scanning FASTA early.",
                    max_records_per_split,
                )
                break
        report["counters"]["seen_records"] += 1
        sid = extract_epi_isl_id(header) or fallback_sequence_id_from_header(header)

        split_name = route_split(sid=sid, train_ids=train_ids, valid_ids=valid_ids, test_ids=test_ids)
        if split_name is None:
            continue

        if split_name == "train":
            found_train_ids.add(sid)
        elif split_name == "time_val":
            found_valid_ids.add(sid)
        elif split_name == "test":
            found_test_ids.add(sid)

        if max_records_per_split is not None and split_write_cap[split_name] >= max_records_per_split:
            report["drop_reasons"][f"split_cap_{split_name}"] += 1
            continue

        seq = normalize_spike_sequence(raw_seq)
        if not seq:
            report["drop_reasons"]["empty_sequence"] += 1
            continue

        extract = extract_rbd(
            seq=seq,
            ref_seq=ref_seq,
            rbd_start=rbd_start,
            rbd_end=rbd_end,
            extraction_mode=extraction_mode,
            suspicious_prefixes=suspicious_prefixes,
            simple_identity_threshold=simple_identity_threshold,
            ref_flank=ref_flank,
            query_flank=query_flank,
        )

        rbd_seq = extract["sequence"]
        if not rbd_seq:
            report["drop_reasons"][extract.get("failure_reason") or "rbd_extraction_failed"] += 1
            continue
        if require_mapping_complete and not bool(extract.get("mapping_complete", False)):
            report["drop_reasons"]["mapping_incomplete_filtered"] += 1
            continue

        # Core AA QC on extracted RBD sequence.
        qc = qc_check_sequence(
            sequence=rbd_seq,
            allowed_aa=allowed_aa,
            max_x_fraction=max_x_fraction,
            min_length=min_length,
            max_length=max_length,
        )
        if not qc.passed:
            report["drop_reasons"][qc.reason] += 1
            continue

        if deduplicate:
            if deduplicate_by in {"sequence", "seq"}:
                if rbd_seq in seen_seq:
                    report["drop_reasons"]["dedup_sequence"] += 1
                    continue
                seen_seq.add(rbd_seq)
            elif deduplicate_by in {"sequence_id", "id"}:
                if sid in seen_id:
                    report["drop_reasons"]["dedup_sequence_id"] += 1
                    continue
                seen_id.add(sid)
            elif deduplicate_by == "none":
                pass
            else:
                if sid in seen_id:
                    report["drop_reasons"]["dedup_sequence_id"] += 1
                    continue
                if rbd_seq in seen_seq:
                    report["drop_reasons"]["dedup_sequence"] += 1
                    continue
                seen_id.add(sid)
                seen_seq.add(rbd_seq)

        meta = metadata_map.get(sid, {})
        collection_date = meta.get("date") or parse_header_date(header) or ""
        lineage = meta.get("lineage", "")
        country = meta.get("country", "")
        region = meta.get("region", "")

        update_date_range(split_name, collection_date)

        rbd_prefix = prefix3(rbd_seq)
        rbd_suffix = suffix3(rbd_seq)

        report["split_counts"][split_name] += 1
        report["lineage_top20_by_split"][split_name][lineage or "__NA__"] += 1
        report["prefix_top20_by_split"][split_name][rbd_prefix or "__NA__"] += 1
        report["suffix_top20_by_split"][split_name][rbd_suffix or "__NA__"] += 1

        if rbd_prefix in suspicious_prefixes:
            c = report["motif_qc"]["suspicious_prefix_counts_by_split"][split_name]
            c[rbd_prefix] += 1
            ex = report["motif_qc"]["suspicious_prefix_examples_by_split"][split_name]
            if len(ex) < 20:
                ex.append(
                    {
                        "sequence_id": sid,
                        "prefix": rbd_prefix,
                        "lineage": lineage,
                        "collection_date": collection_date,
                        "extraction_method": extract.get("extraction_method", ""),
                        "mapping_complete": bool(extract.get("mapping_complete", False)),
                        "failure_reason": extract.get("failure_reason", ""),
                    }
                )

        row = {
            "sequence_id": sid,
            "sequence": rbd_seq,
            "collection_date": collection_date,
            "lineage": lineage,
            "country": country,
            "region": region,
            "split": split_name,
            "protein_region": region_target,
            "source_file": os.path.basename(full_spike_fasta),
            "extraction_method": extract.get("extraction_method", ""),
            "rbd_start_ref": rbd_start,
            "rbd_end_ref": rbd_end,
            "rbd_length": len(rbd_seq),
            "rbd_x_ratio": f"{x_ratio(rbd_seq):.6f}",
            "rbd_prefix_3aa": rbd_prefix,
            "rbd_suffix_3aa": rbd_suffix,
            "mapping_complete": normalize_bool(bool(extract.get("mapping_complete", False))),
            "num_gaps_in_ref_window": int(extract.get("num_gaps_in_ref_window", 0)),
            "num_insertions_in_ref_window": int(extract.get("num_insertions_in_ref_window", 0)),
            "requires_alignment": normalize_bool(bool(extract.get("requires_alignment", False))),
            "extraction_status": extract.get("extraction_status", ""),
            "failure_reason": extract.get("failure_reason", ""),
        }

        writers[split_name].writerow(row)
        split_write_cap[split_name] += 1
        report["counters"]["written_records"] += 1

        if extract.get("extraction_method") == "pairwise_aligned":
            report["counters"]["pairwise_aligned_records"] += 1
        elif extract.get("extraction_method") == "simple_slice":
            report["counters"]["simple_slice_records"] += 1

    close_handles(handles)

    report["missing_ids"]["train_ids_not_found_in_full_spike_fasta"] = max(0, len(train_ids - found_train_ids))
    report["missing_ids"]["valid_ids_not_found_in_full_spike_fasta"] = max(0, len(valid_ids - found_valid_ids))
    report["missing_ids"]["test_ids_not_found_in_full_spike_fasta"] = max(0, len(test_ids - found_test_ids))

    report["split_counts"] = dict(report["split_counts"])
    report["drop_reasons"] = dict(report["drop_reasons"])
    report["counters"] = dict(report["counters"])

    report["lineage_top20_by_split"] = {
        k: dict(v.most_common(20)) for k, v in report["lineage_top20_by_split"].items()
    }
    report["prefix_top20_by_split"] = {
        k: dict(v.most_common(20)) for k, v in report["prefix_top20_by_split"].items()
    }
    report["suffix_top20_by_split"] = {
        k: dict(v.most_common(20)) for k, v in report["suffix_top20_by_split"].items()
    }
    report["motif_qc"]["suspicious_prefix_counts_by_split"] = {
        k: dict(v) for k, v in report["motif_qc"]["suspicious_prefix_counts_by_split"].items()
    }
    report["motif_qc"]["suspicious_prefix_examples_by_split"] = {
        k: v for k, v in report["motif_qc"]["suspicious_prefix_examples_by_split"].items()
    }

    report_path = os.path.join(str(paths.output_dir()), "prepare_rbd_aligned_report.json")
    save_json(report, report_path)

    LOGGER.info("Prepared files:")
    for split, path in output_paths.items():
        LOGGER.info("  %s -> %s", split, path)
    LOGGER.info("Split counts: %s", json.dumps(report["split_counts"], ensure_ascii=False))
    LOGGER.info("Report: %s", report_path)

    # E) Explicit motif QC signal.
    suspicious_in_test = report["motif_qc"]["suspicious_prefix_counts_by_split"].get("test", {})
    if suspicious_in_test:
        LOGGER.warning(
            "Motif QC: suspicious test prefixes still present after aligned extraction: %s. "
            "Please verify whether these are non-standard full-length Spike records or coordinate/schema mismatch.",
            suspicious_in_test,
        )


def main():
    args = parse_args()
    cfg = load_config(args.config)
    overrides = parse_kv_overrides(args.override)
    cfg = deep_update(cfg, overrides)

    log_path = setup_logging(output_dir=str(paths.output_dir()), log_name="prepare_rbd_aligned.log")
    LOGGER.info("Config=%s", args.config)
    if overrides:
        LOGGER.info("Overrides=%s", overrides)
    LOGGER.info("Log file=%s", log_path)

    prepare_main(cfg, max_records_per_split=args.max_records_per_split)


if __name__ == "__main__":
    main()
