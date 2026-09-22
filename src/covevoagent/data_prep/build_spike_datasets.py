#!/usr/bin/env python3
"""
SARS-CoV-2 Spike data processing script (friendly to tens of millions of records, streaming)

Core capabilities:
1) Raw data profile
2) Metadata cleaning and EPI_ISL deduplication
3) FASTA index construction (length / X ratio / hash)
4) FASTA index + clean metadata inner join and quality filtering
5) DAPT dataset sampling (frequency-aware / balanced)
6) Time split (train/valid/test + variant epoch)
7) Variants statistics trend summary
8) Tree-building subset sampling

Notes:
- Standard library + sqlite3 only, to keep the peak memory footprint as low as possible.
- Large files are read in streaming mode by default, avoiding a one-shot read into memory.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
from covevoagent import paths


STD_AA = set("ACDEFGHIKLMNPQRSTVWY")
EPI_RE = re.compile(r"EPI_ISL_[0-9]+")
DATE_ANY_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
UTC_TZ = getattr(dt, "UTC", dt.timezone.utc)


def utc_now() -> dt.datetime:
    return dt.datetime.now(UTC_TZ)


def utc_today() -> dt.date:
    return utc_now().date()


def log(msg: str) -> None:
    now = utc_now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now} UTC] {msg}", file=sys.stderr)


def ensure_outdirs(outdir: str) -> Dict[str, str]:
    paths = {
        "root": outdir,
        "reports": os.path.join(outdir, "reports"),
        "tables": os.path.join(outdir, "tables"),
        "fasta": os.path.join(outdir, "fasta"),
        "splits": os.path.join(outdir, "splits"),
        "temp": os.path.join(outdir, "temp"),
    }
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths


def normalize_header_name(name: str) -> str:
    s = name.strip().lower()
    s = s.replace(".", " ").replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def detect_column(headers: Sequence[str], candidates: Sequence[str]) -> Optional[int]:
    norm_headers = [normalize_header_name(h) for h in headers]
    norm_candidates = [normalize_header_name(c) for c in candidates]

    for c in norm_candidates:
        for i, h in enumerate(norm_headers):
            if h == c:
                return i

    for c in norm_candidates:
        for i, h in enumerate(norm_headers):
            if c in h:
                return i
    return None


def detect_metadata_columns(headers: Sequence[str]) -> Dict[str, Optional[int]]:
    return {
        "accession_id": detect_column(headers, ["Accession ID", "accession"]),
        "related_id": detect_column(headers, ["Related ID", "related"]),
        "lineage": detect_column(headers, ["Lineage", "pango lineage"]),
        "nuc_completeness": detect_column(headers, ["Nuc.Completeness", "nuc completeness"]),
        "sequence_length": detect_column(headers, ["Sequence Length", "length"]),
        "sequence_quality": detect_column(headers, ["Sequence Quality", "quality"]),
        "host": detect_column(headers, ["Host"]),
        "sample_collection_date": detect_column(headers, ["Sample Collection Date", "collection date"]),
        "location": detect_column(headers, ["Location"]),
        "originating_lab": detect_column(headers, ["Originating Lab"]),
        "submission_date": detect_column(headers, ["Submission Date"]),
        "submitting_lab": detect_column(headers, ["Submitting Lab"]),
        "data_source": detect_column(headers, ["Data Source", "source"]),
    }


def detect_variants_columns(headers: Sequence[str]) -> Dict[str, Optional[int]]:
    return {
        "country": detect_column(headers, ["Country"]),
        "week": detect_column(headers, ["Week prior to", "week"]),
        "type": detect_column(headers, ["Type"]),
        "value": detect_column(headers, ["Value", "label"]),
        "count": detect_column(headers, ["Submission Count", "count"]),
        "total_country_week": detect_column(headers, ["Total per Country and Week"]),
    }


def safe_get(row: Sequence[str], idx: Optional[int]) -> str:
    if idx is None:
        return ""
    if idx < 0 or idx >= len(row):
        return ""
    return row[idx].strip()


def extract_epi_ids(text: str) -> List[str]:
    if not text:
        return []
    return EPI_RE.findall(text)


def parse_location(location: str) -> Tuple[str, str]:
    if not location:
        return "", ""
    parts = [p.strip() for p in location.split("/")]
    parts = [p for p in parts if p]
    if not parts:
        return "", ""
    country = parts[0]
    region = " / ".join(parts[1:]) if len(parts) > 1 else ""
    return country, region


def parse_full_date(date_str: str) -> Optional[dt.date]:
    s = (date_str or "").strip()
    if not s:
        return None
    parts = s.split("-")
    if len(parts) != 3:
        return None
    if not all(p.isdigit() for p in parts):
        return None
    y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def parse_sample_date(sample_raw: str, submission_raw: str, today: dt.date) -> Tuple[str, str]:
    """
    return: (normalized_date_for_filter, sample_date_precision)

    sample_date_precision:
      day | month | year | invalid | missing | future | after_submission
    """
    s = (sample_raw or "").strip()
    if not s or s.lower() == "null":
        return "", "missing"

    parts = s.split("-")
    base_precision = "invalid"
    norm_date: Optional[dt.date] = None

    if len(parts) == 3 and all(p.isdigit() for p in parts):
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
        try:
            norm_date = dt.date(y, m, d)
            base_precision = "day"
        except ValueError:
            return "", "invalid"
    elif len(parts) == 2 and all(p.isdigit() for p in parts):
        y, m = int(parts[0]), int(parts[1])
        try:
            norm_date = dt.date(y, m, 1)
            base_precision = "month"
        except ValueError:
            return "", "invalid"
    elif len(parts) == 1 and parts[0].isdigit():
        y = int(parts[0])
        try:
            norm_date = dt.date(y, 1, 1)
            base_precision = "year"
        except ValueError:
            return "", "invalid"
    else:
        return "", "invalid"

    if norm_date is None:
        return "", "invalid"

    if norm_date > today:
        return norm_date.isoformat(), "future"

    sub_date = parse_full_date(submission_raw)
    if sub_date is not None and norm_date > sub_date:
        return norm_date.isoformat(), "after_submission"

    return norm_date.isoformat(), base_precision


def parse_fasta_date_token(header: str) -> Tuple[str, str]:
    """
    Returns (fasta_date_token, fasta_date_status).
    status: valid | invalid | missing
    """
    m = DATE_ANY_RE.search(header)
    if not m:
        return "", "missing"
    y, mm, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        d = dt.date(y, mm, dd)
        return d.isoformat(), "valid"
    except ValueError:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}", "invalid"


def stream_fasta(path: str) -> Iterator[Tuple[str, str]]:
    header = None
    seq_chunks: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line:
                continue
            line = line.rstrip("\n\r")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_chunks)
                header = line[1:]
                seq_chunks = []
            else:
                if header is None:
                    continue
                seq_chunks.append(line.strip())
        if header is not None:
            yield header, "".join(seq_chunks)


def normalize_sequence(seq: str, drop_terminal_stop: bool = True) -> str:
    """
    Normalize the sequence format:
    1) Convert to uppercase
    2) Optionally strip the terminal stop character '*'
    """
    s = (seq or "").strip().upper()
    if drop_terminal_stop and s.endswith("*"):
        s = s[:-1]
    return s


def analyze_sequence(seq: str) -> Tuple[int, int, float, int, bool, str]:
    # Strip the terminal stop character before counting, so that the length / X ratio / hash
    # stay consistent with the downstream output.
    s = normalize_sequence(seq, drop_terminal_stop=True)
    seq_len = len(s)
    x_count = s.count("X")
    nonstd = 0
    for ch in s:
        if ch == "X":
            continue
        if ch not in STD_AA:
            nonstd += 1
    x_ratio = (x_count / seq_len) if seq_len > 0 else 1.0
    has_nonstd = nonstd > 0
    seq_hash = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return seq_len, x_count, x_ratio, nonstd, has_nonstd, seq_hash


def is_human_host(host: str) -> bool:
    h = (host or "").strip().lower()
    return h in {"homo sapiens", "homo sapiens."}


def lineage_assigned(lineage: str) -> bool:
    if not lineage:
        return False
    s = lineage.strip().lower()
    if not s:
        return False
    if s in {"unassigned", "unknown", "na", "null", "none", "-"}:
        return False
    return True


def source_is_preferred(source: str, preferred: str = "GISAID") -> bool:
    return (source or "").strip().lower() == preferred.strip().lower()


def metadata_score_tuple(
    sample_date_precision: str,
    host: str,
    lineage: str,
    source_database: str,
    sample_date: str,
    date_min: str,
    date_max: str,
) -> Tuple[int, int, int, int, int]:
    precision_rank = {
        "day": 4,
        "month": 3,
        "year": 2,
        "after_submission": 1,
        "future": 1,
        "invalid": 0,
        "missing": 0,
    }.get(sample_date_precision, 0)

    valid_in_range = 0
    if sample_date_precision in {"day", "month", "year"} and sample_date:
        if date_min <= sample_date <= date_max:
            valid_in_range = 1

    return (
        precision_rank,
        valid_in_range,
        1 if is_human_host(host) else 0,
        1 if lineage_assigned(lineage) else 0,
        1 if source_is_preferred(source_database) else 0,
    )


def fasta_score_tuple(
    sequence_length: int,
    x_ratio: float,
    non_standard_aa_count: int,
    metadata_sample_date: str,
    fasta_date_token: str,
    fasta_date_status: str,
) -> Tuple[int, float, int, int, int]:
    is_full = 1 if 1268 <= sequence_length <= 1274 else 0
    len_dist = abs(sequence_length - 1273)

    date_match = 0
    if (
        metadata_sample_date
        and fasta_date_status == "valid"
        and fasta_date_token
        and metadata_sample_date == fasta_date_token
    ):
        date_match = 1

    return (
        is_full,
        -x_ratio,
        -non_standard_aa_count,
        -len_dist,
        date_match,
    )


def init_sqlite(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=FILE;")
    return conn


def write_warning(path: str, message: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def cmd_clean_metadata(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)
    warnings_path = os.path.join(out["reports"], "04_warnings.log")

    db_path = os.path.join(out["temp"], "clean_metadata.sqlite")
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = init_sqlite(db_path)
    conn.execute(
        """
        CREATE TABLE metadata_best (
            epi_isl_id TEXT PRIMARY KEY,
            sample_collection_date_raw TEXT,
            sample_collection_date TEXT,
            sample_date_precision TEXT,
            submission_date TEXT,
            host TEXT,
            country TEXT,
            region TEXT,
            lineage TEXT,
            source_database TEXT,
            clade TEXT,
            variant TEXT,
            sequence_length_nt TEXT,
            originating_lab TEXT,
            submitting_lab TEXT,
            metadata_row_index INTEGER,
            score_precision INTEGER,
            score_in_range INTEGER,
            score_human INTEGER,
            score_lineage INTEGER,
            score_source INTEGER
        );
        """
    )

    today = utc_today()

    rows_total = 0
    rows_no_epi = 0
    token_total = 0
    duplicate_conflicts = 0

    log("[clean-metadata] starting metadata scan")
    with open(args.metadata, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        headers = next(reader)
        col = detect_metadata_columns(headers)

        for row_idx, row in enumerate(reader, start=2):
            rows_total += 1

            accession = safe_get(row, col["accession_id"])
            related = safe_get(row, col["related_id"])
            epi_ids = extract_epi_ids(f"{accession} {related}")
            if not epi_ids:
                rows_no_epi += 1
                if rows_no_epi <= args.max_warning_examples:
                    write_warning(
                        warnings_path,
                        f"[metadata_no_epi] row={row_idx} accession={accession} related={related}",
                    )
                continue

            sample_raw = safe_get(row, col["sample_collection_date"])
            submission = safe_get(row, col["submission_date"])
            sample_norm, sample_precision = parse_sample_date(sample_raw, submission, today)

            host = safe_get(row, col["host"])
            lineage = safe_get(row, col["lineage"])
            source = safe_get(row, col["data_source"])
            seq_len_nt = safe_get(row, col["sequence_length"])
            originating_lab = safe_get(row, col["originating_lab"])
            submitting_lab = safe_get(row, col["submitting_lab"])
            location = safe_get(row, col["location"])
            country, region = parse_location(location)

            score = metadata_score_tuple(
                sample_precision,
                host,
                lineage,
                source,
                sample_norm,
                args.date_min,
                args.date_max,
            )

            unique_epi = list(dict.fromkeys(epi_ids))
            token_total += len(unique_epi)

            for epi in unique_epi:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO metadata_best (
                        epi_isl_id,
                        sample_collection_date_raw,
                        sample_collection_date,
                        sample_date_precision,
                        submission_date,
                        host,
                        country,
                        region,
                        lineage,
                        source_database,
                        clade,
                        variant,
                        sequence_length_nt,
                        originating_lab,
                        submitting_lab,
                        metadata_row_index,
                        score_precision,
                        score_in_range,
                        score_human,
                        score_lineage,
                        score_source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        epi,
                        sample_raw,
                        sample_norm,
                        sample_precision,
                        submission,
                        host,
                        country,
                        region,
                        lineage,
                        source,
                        "",
                        "",
                        seq_len_nt,
                        originating_lab,
                        submitting_lab,
                        row_idx,
                        score[0],
                        score[1],
                        score[2],
                        score[3],
                        score[4],
                    ),
                )

                if cur.rowcount == 0:
                    duplicate_conflicts += 1
                    old = conn.execute(
                        """
                        SELECT score_precision, score_in_range, score_human, score_lineage, score_source
                        FROM metadata_best WHERE epi_isl_id = ?
                        """,
                        (epi,),
                    ).fetchone()
                    old_score = tuple(old) if old else (-1, -1, -1, -1, -1)
                    if score > old_score:
                        conn.execute(
                            """
                            UPDATE metadata_best
                            SET
                              sample_collection_date_raw = ?,
                              sample_collection_date = ?,
                              sample_date_precision = ?,
                              submission_date = ?,
                              host = ?,
                              country = ?,
                              region = ?,
                              lineage = ?,
                              source_database = ?,
                              clade = ?,
                              variant = ?,
                              sequence_length_nt = ?,
                              originating_lab = ?,
                              submitting_lab = ?,
                              metadata_row_index = ?,
                              score_precision = ?,
                              score_in_range = ?,
                              score_human = ?,
                              score_lineage = ?,
                              score_source = ?
                            WHERE epi_isl_id = ?
                            """,
                            (
                                sample_raw,
                                sample_norm,
                                sample_precision,
                                submission,
                                host,
                                country,
                                region,
                                lineage,
                                source,
                                "",
                                "",
                                seq_len_nt,
                                originating_lab,
                                submitting_lab,
                                row_idx,
                                score[0],
                                score[1],
                                score[2],
                                score[3],
                                score[4],
                                epi,
                            ),
                        )

            if rows_total % args.progress_every == 0:
                conn.commit()
                log(f"[clean-metadata] rows={rows_total:,} tokens={token_total:,}")

    conn.commit()

    out_table = os.path.join(out["tables"], "01_clean_metadata.tsv")
    with open(out_table, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(
            [
                "epi_isl_id",
                "sample_collection_date_raw",
                "sample_collection_date",
                "sample_date_precision",
                "submission_date",
                "host",
                "country",
                "region",
                "lineage",
                "source_database",
                "clade",
                "variant",
                "sequence_length_nt",
                "originating_lab",
                "submitting_lab",
                "metadata_row_index",
            ]
        )

        cur = conn.execute(
            """
            SELECT
              epi_isl_id,
              sample_collection_date_raw,
              sample_collection_date,
              sample_date_precision,
              submission_date,
              host,
              country,
              region,
              lineage,
              source_database,
              clade,
              variant,
              sequence_length_nt,
              originating_lab,
              submitting_lab,
              metadata_row_index
            FROM metadata_best
            ORDER BY epi_isl_id
            """
        )

        n_out = 0
        for r in cur:
            writer.writerow(r)
            n_out += 1
            if n_out % args.progress_every == 0:
                log(f"[clean-metadata] exported={n_out:,}")

    stats = {
        "rows_total": rows_total,
        "rows_without_epi": rows_no_epi,
        "epi_tokens_total": token_total,
        "deduplicated_rows": n_out,
        "duplicate_conflicts": duplicate_conflicts,
        "output_table": out_table,
    }
    with open(os.path.join(out["reports"], "clean_metadata_stats.json"), "w", encoding="utf-8") as jf:
        json.dump(stats, jf, ensure_ascii=False, indent=2)

    conn.close()
    log(f"[clean-metadata] done: {out_table}")


def cmd_index_fasta(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)
    warnings_path = os.path.join(out["reports"], "04_warnings.log")

    out_index = args.out_index or os.path.join(out["tables"], "fasta_index.tsv")

    total_records = 0
    no_epi = 0

    bins_len = Counter()
    bins_x = Counter()

    with open(out_index, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(
            [
                "record_index",
                "epi_isl_id",
                "fasta_header",
                "sequence_length",
                "x_count",
                "x_ratio",
                "non_standard_aa_count",
                "has_non_standard_aa",
                "sequence_hash",
                "fasta_date_token",
                "fasta_date_status",
            ]
        )

        for i, (header, seq) in enumerate(stream_fasta(args.fasta), start=1):
            total_records += 1
            epi_ids = extract_epi_ids(header)
            epi = epi_ids[0] if epi_ids else ""
            if not epi:
                no_epi += 1
                if no_epi <= args.max_warning_examples:
                    write_warning(warnings_path, f"[fasta_no_epi] record={i} header={header}")

            seq_len, x_count, x_ratio, nonstd, has_nonstd, seq_hash = analyze_sequence(seq)
            date_token, date_status = parse_fasta_date_token(header)

            if seq_len < 1200:
                bins_len["lt1200"] += 1
            elif 1268 <= seq_len <= 1274:
                bins_len["1268_1274"] += 1
            else:
                bins_len["other"] += 1

            if x_ratio <= 0.01:
                bins_x["le_0.01"] += 1
            elif x_ratio <= 0.05:
                bins_x["0.01_0.05"] += 1
            else:
                bins_x["gt_0.05"] += 1

            writer.writerow(
                [
                    i,
                    epi,
                    header,
                    seq_len,
                    x_count,
                    f"{x_ratio:.8f}",
                    nonstd,
                    "1" if has_nonstd else "0",
                    seq_hash,
                    date_token,
                    date_status,
                ]
            )

            if i % args.progress_every == 0:
                log(f"[index-fasta] records={i:,}")

    stats = {
        "total_records": total_records,
        "records_without_epi": no_epi,
        "length_bins": bins_len,
        "x_ratio_bins": bins_x,
        "output_index": out_index,
    }

    with open(os.path.join(out["reports"], "fasta_index_stats.json"), "w", encoding="utf-8") as jf:
        json.dump(stats, jf, ensure_ascii=False, indent=2)

    log(f"[index-fasta] done: {out_index}")


def load_clean_metadata_to_sqlite(conn: sqlite3.Connection, clean_metadata_tsv: str, progress_every: int) -> int:
    conn.execute("DROP TABLE IF EXISTS metadata;")
    conn.execute(
        """
        CREATE TABLE metadata (
            epi_isl_id TEXT PRIMARY KEY,
            sample_collection_date_raw TEXT,
            sample_collection_date TEXT,
            sample_date_precision TEXT,
            submission_date TEXT,
            host TEXT,
            country TEXT,
            region TEXT,
            lineage TEXT,
            source_database TEXT,
            clade TEXT,
            variant TEXT,
            sequence_length_nt TEXT,
            originating_lab TEXT,
            submitting_lab TEXT,
            metadata_row_index INTEGER
        );
        """
    )

    count = 0
    with open(clean_metadata_tsv, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.get("epi_isl_id", ""),
                    row.get("sample_collection_date_raw", ""),
                    row.get("sample_collection_date", ""),
                    row.get("sample_date_precision", ""),
                    row.get("submission_date", ""),
                    row.get("host", ""),
                    row.get("country", ""),
                    row.get("region", ""),
                    row.get("lineage", ""),
                    row.get("source_database", ""),
                    row.get("clade", ""),
                    row.get("variant", ""),
                    row.get("sequence_length_nt", ""),
                    row.get("originating_lab", ""),
                    row.get("submitting_lab", ""),
                    int(row.get("metadata_row_index", "0") or 0),
                ),
            )
            count += 1
            if count % progress_every == 0:
                conn.commit()
                log(f"[build-clean] metadata loaded={count:,}")
    conn.commit()
    return count


def load_fasta_index_best_to_sqlite(
    conn: sqlite3.Connection,
    fasta_index_tsv: str,
    progress_every: int,
    warnings_path: str,
) -> Tuple[int, int, int]:
    conn.execute("DROP TABLE IF EXISTS fasta_best;")
    conn.execute(
        """
        CREATE TABLE fasta_best (
            epi_isl_id TEXT PRIMARY KEY,
            record_index INTEGER,
            fasta_header TEXT,
            sequence_length INTEGER,
            x_count INTEGER,
            x_ratio REAL,
            non_standard_aa_count INTEGER,
            has_non_standard_aa INTEGER,
            sequence_hash TEXT,
            fasta_date_token TEXT,
            fasta_date_status TEXT
        );
        """
    )

    rows_total = 0
    rows_with_epi = 0
    duplicate_conflicts = 0

    with open(fasta_index_tsv, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows_total += 1
            epi = (row.get("epi_isl_id", "") or "").strip()
            if not epi:
                continue
            rows_with_epi += 1

            rec = (
                epi,
                int(row.get("record_index", "0") or 0),
                row.get("fasta_header", ""),
                int(row.get("sequence_length", "0") or 0),
                int(row.get("x_count", "0") or 0),
                float(row.get("x_ratio", "1") or 1.0),
                int(row.get("non_standard_aa_count", "0") or 0),
                int(row.get("has_non_standard_aa", "0") or 0),
                row.get("sequence_hash", ""),
                row.get("fasta_date_token", ""),
                row.get("fasta_date_status", ""),
            )

            cur = conn.execute(
                """
                INSERT OR IGNORE INTO fasta_best VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rec,
            )

            if cur.rowcount == 0:
                duplicate_conflicts += 1
                old = conn.execute(
                    """
                    SELECT sequence_length, x_ratio, non_standard_aa_count, fasta_date_token, fasta_date_status
                    FROM fasta_best WHERE epi_isl_id = ?
                    """,
                    (epi,),
                ).fetchone()

                if old is None:
                    continue

                meta_date_row = conn.execute(
                    "SELECT sample_collection_date FROM metadata WHERE epi_isl_id = ?",
                    (epi,),
                ).fetchone()
                meta_date = meta_date_row[0] if meta_date_row else ""

                new_score = fasta_score_tuple(
                    rec[3], rec[5], rec[6], meta_date, rec[9], rec[10]
                )
                old_score = fasta_score_tuple(
                    int(old[0]), float(old[1]), int(old[2]), meta_date, old[3], old[4]
                )

                if new_score > old_score:
                    conn.execute(
                        """
                        UPDATE fasta_best
                        SET
                          record_index = ?,
                          fasta_header = ?,
                          sequence_length = ?,
                          x_count = ?,
                          x_ratio = ?,
                          non_standard_aa_count = ?,
                          has_non_standard_aa = ?,
                          sequence_hash = ?,
                          fasta_date_token = ?,
                          fasta_date_status = ?
                        WHERE epi_isl_id = ?
                        """,
                        (
                            rec[1],
                            rec[2],
                            rec[3],
                            rec[4],
                            rec[5],
                            rec[6],
                            rec[7],
                            rec[8],
                            rec[9],
                            rec[10],
                            epi,
                        ),
                    )

                    if duplicate_conflicts <= 20:
                        write_warning(
                            warnings_path,
                            f"[fasta_duplicate_replaced] epi={epi} old_score={old_score} new_score={new_score}",
                        )

            if rows_total % progress_every == 0:
                conn.commit()
                log(f"[build-clean] fasta_index loaded={rows_total:,}, with_epi={rows_with_epi:,}")

    conn.commit()
    return rows_total, rows_with_epi, duplicate_conflicts


def export_query_to_tsv(conn: sqlite3.Connection, query: str, out_path: str, header: Sequence[str], progress_every: int) -> int:
    n = 0
    with open(out_path, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(list(header))
        cur = conn.execute(query)
        for row in cur:
            writer.writerow(row)
            n += 1
            if n % progress_every == 0:
                log(f"[export] {os.path.basename(out_path)} rows={n:,}")
    return n


def write_filtering_summary(out_path: str, rows: List[Tuple[str, int, int, str]]) -> None:
    with open(out_path, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(["step_name", "input_count", "output_count", "removed_count", "removed_percent", "note"])
        for step_name, in_cnt, out_cnt, note in rows:
            removed = in_cnt - out_cnt
            pct = (removed / in_cnt * 100.0) if in_cnt > 0 else 0.0
            writer.writerow([step_name, in_cnt, out_cnt, removed, f"{pct:.6f}", note])


def cmd_build_clean(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)
    warnings_path = os.path.join(out["reports"], "04_warnings.log")

    db_path = os.path.join(out["temp"], "build_clean.sqlite")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = init_sqlite(db_path)

    log("[build-clean] loading clean metadata")
    metadata_n = load_clean_metadata_to_sqlite(conn, args.metadata_clean, args.progress_every)

    log("[build-clean] loading the fasta index and deduplicating by EPI")
    fasta_total, fasta_with_epi, fasta_dup_conflicts = load_fasta_index_best_to_sqlite(
        conn, args.fasta_index, args.progress_every, warnings_path
    )

    fasta_unique = conn.execute("SELECT COUNT(*) FROM fasta_best").fetchone()[0]

    conn.execute("DROP TABLE IF EXISTS clean_join;")
    conn.execute(
        """
        CREATE TABLE clean_join AS
        SELECT
          f.epi_isl_id,
          f.record_index,
          f.fasta_header,
          f.sequence_length,
          f.x_count,
          f.x_ratio,
          f.non_standard_aa_count,
          f.has_non_standard_aa,
          f.sequence_hash,
          f.fasta_date_token,
          f.fasta_date_status,
          m.sample_collection_date_raw,
          m.sample_collection_date,
          m.sample_date_precision,
          m.submission_date,
          m.host,
          m.country,
          m.region,
          m.lineage,
          m.source_database,
          m.clade,
          m.variant,
          m.sequence_length_nt,
          m.originating_lab,
          m.submitting_lab
        FROM fasta_best f
        INNER JOIN metadata m
          ON f.epi_isl_id = m.epi_isl_id
        """
    )
    conn.commit()

    intersection_n = conn.execute("SELECT COUNT(*) FROM clean_join").fetchone()[0]

    clean_table = os.path.join(out["tables"], "02_clean_sequence_metadata.tsv")
    export_query_to_tsv(
        conn,
        """
        SELECT
          epi_isl_id,
          record_index,
          fasta_header,
          sequence_length,
          x_count,
          x_ratio,
          non_standard_aa_count,
          has_non_standard_aa,
          sequence_hash,
          fasta_date_token,
          fasta_date_status,
          sample_collection_date_raw,
          sample_collection_date,
          sample_date_precision,
          submission_date,
          host,
          country,
          region,
          lineage,
          source_database,
          clade,
          variant,
          sequence_length_nt,
          originating_lab,
          submitting_lab
        FROM clean_join
        ORDER BY epi_isl_id
        """,
        clean_table,
        [
            "epi_isl_id",
            "record_index",
            "fasta_header",
            "sequence_length",
            "x_count",
            "x_ratio",
            "non_standard_aa_count",
            "has_non_standard_aa",
            "sequence_hash",
            "fasta_date_token",
            "fasta_date_status",
            "sample_collection_date_raw",
            "sample_collection_date",
            "sample_date_precision",
            "submission_date",
            "host",
            "country",
            "region",
            "lineage",
            "source_database",
            "clade",
            "variant",
            "sequence_length_nt",
            "originating_lab",
            "submitting_lab",
        ],
        args.progress_every,
    )

    # Filtering statistics
    c_inter = intersection_n
    c_valid_date = conn.execute(
        """
        SELECT COUNT(*) FROM clean_join
        WHERE sample_date_precision IN ('day','month','year')
          AND sample_collection_date >= ?
          AND sample_collection_date <= ?
        """,
        (args.date_min, args.date_max),
    ).fetchone()[0]

    c_host_human = conn.execute(
        """
        SELECT COUNT(*) FROM clean_join
        WHERE sample_date_precision IN ('day','month','year')
          AND sample_collection_date >= ? AND sample_collection_date <= ?
          AND lower(trim(host)) = 'homo sapiens'
        """,
        (args.date_min, args.date_max),
    ).fetchone()[0]

    c_dapt_len = conn.execute(
        """
        SELECT COUNT(*) FROM clean_join
        WHERE sample_date_precision IN ('day','month','year')
          AND sample_collection_date >= ? AND sample_collection_date <= ?
          AND lower(trim(host)) = 'homo sapiens'
          AND sequence_length >= ?
        """,
        (args.date_min, args.date_max, args.dapt_min_len),
    ).fetchone()[0]

    c_dapt_x = conn.execute(
        """
        SELECT COUNT(*) FROM clean_join
        WHERE sample_date_precision IN ('day','month','year')
          AND sample_collection_date >= ? AND sample_collection_date <= ?
          AND lower(trim(host)) = 'homo sapiens'
          AND sequence_length >= ?
          AND x_ratio <= ?
          AND has_non_standard_aa = 0
        """,
        (args.date_min, args.date_max, args.dapt_min_len, args.dapt_max_x_ratio),
    ).fetchone()[0]

    c_hq_len = conn.execute(
        """
        SELECT COUNT(*) FROM clean_join
        WHERE sample_date_precision = 'day'
          AND sample_collection_date >= ? AND sample_collection_date <= ?
          AND lower(trim(host)) = 'homo sapiens'
          AND sequence_length >= ? AND sequence_length <= ?
        """,
        (args.date_min, args.date_max, args.hq_min_len, args.hq_max_len),
    ).fetchone()[0]

    c_hq_x = conn.execute(
        """
        SELECT COUNT(*) FROM clean_join
        WHERE sample_date_precision = 'day'
          AND sample_collection_date >= ? AND sample_collection_date <= ?
          AND lower(trim(host)) = 'homo sapiens'
          AND sequence_length >= ? AND sequence_length <= ?
          AND x_ratio <= ?
          AND has_non_standard_aa = 0
          AND lineage IS NOT NULL
          AND trim(lineage) <> ''
          AND lower(trim(lineage)) <> 'unassigned'
        """,
        (
            args.date_min,
            args.date_max,
            args.hq_min_len,
            args.hq_max_len,
            args.hq_max_x_ratio,
        ),
    ).fetchone()[0]

    summary_rows = [
        ("raw_fasta", fasta_total, fasta_with_epi, "FASTA total records -> with EPI_ISL"),
        ("fasta_unique_epi_isl", fasta_with_epi, fasta_unique, "deduplicated by epi_isl_id"),
        ("metadata_unique_epi_isl", metadata_n, metadata_n, "clean metadata already deduplicated by epi_isl_id"),
        ("fasta_metadata_intersection", min(fasta_unique, metadata_n), c_inter, "inner join"),
        ("valid_date", c_inter, c_valid_date, "date precision + date range filter"),
        ("host_human", c_valid_date, c_host_human, "Host == Homo sapiens"),
        ("dapt_len_filter", c_host_human, c_dapt_len, f"sequence_length >= {args.dapt_min_len}"),
        ("dapt_x_filter", c_dapt_len, c_dapt_x, f"x_ratio <= {args.dapt_max_x_ratio} and no non-standard aa"),
        (
            "high_quality_len_filter",
            c_host_human,
            c_hq_len,
            f"{args.hq_min_len} <= len <= {args.hq_max_len}, day-level date",
        ),
        (
            "high_quality_x_filter",
            c_hq_len,
            c_hq_x,
            f"x_ratio <= {args.hq_max_x_ratio}, no non-standard aa, lineage assigned",
        ),
    ]

    filter_summary_path = os.path.join(out["reports"], "01_filtering_summary.tsv")
    write_filtering_summary(filter_summary_path, summary_rows)

    # Export the high-quality ID list (for downstream tree building / validation)
    hq_ids_path = os.path.join(out["splits"], "high_quality_ids.txt")
    with open(hq_ids_path, "w", encoding="utf-8") as wf:
        cur = conn.execute(
            """
            SELECT epi_isl_id FROM clean_join
            WHERE sample_date_precision = 'day'
              AND sample_collection_date >= ? AND sample_collection_date <= ?
              AND lower(trim(host)) = 'homo sapiens'
              AND sequence_length >= ? AND sequence_length <= ?
              AND x_ratio <= ?
              AND has_non_standard_aa = 0
              AND lineage IS NOT NULL
              AND trim(lineage) <> ''
              AND lower(trim(lineage)) <> 'unassigned'
            ORDER BY epi_isl_id
            """,
            (
                args.date_min,
                args.date_max,
                args.hq_min_len,
                args.hq_max_len,
                args.hq_max_x_ratio,
            ),
        )
        for (epi,) in cur:
            wf.write(epi + "\n")

    dataset_stats = {
        "fasta_total": fasta_total,
        "fasta_with_epi": fasta_with_epi,
        "fasta_unique_epi": fasta_unique,
        "metadata_unique_epi": metadata_n,
        "intersection": intersection_n,
        "dapt_candidates": c_dapt_x,
        "high_quality_candidates": c_hq_x,
        "fasta_duplicate_conflicts": fasta_dup_conflicts,
        "clean_table": clean_table,
        "filtering_summary": filter_summary_path,
    }

    with open(os.path.join(out["reports"], "03_dataset_statistics.json"), "w", encoding="utf-8") as jf:
        json.dump(dataset_stats, jf, ensure_ascii=False, indent=2)

    conn.close()
    log(f"[build-clean] done: {clean_table}")


def row_meets_dapt_filter(row: Dict[str, str], args: argparse.Namespace) -> bool:
    precision = (row.get("sample_date_precision", "") or "").strip()
    date_s = (row.get("sample_collection_date", "") or "").strip()
    if precision not in {"day", "month", "year"}:
        return False
    if not date_s:
        return False
    if not (args.date_min <= date_s <= args.date_max):
        return False
    if not is_human_host(row.get("host", "")):
        return False

    try:
        seq_len = int(row.get("sequence_length", "0") or 0)
        x_ratio = float(row.get("x_ratio", "1") or 1.0)
        nonstd = int(row.get("non_standard_aa_count", "0") or 0)
    except ValueError:
        return False

    if seq_len < args.dapt_min_len:
        return False
    if x_ratio > args.dapt_max_x_ratio:
        return False
    if nonstd > 0:
        return False
    return True


def row_meets_dapt_mode_window(row: Dict[str, str], args: argparse.Namespace) -> bool:
    """
    DAPT mode window control:
    - evaluation: only natural sequences inside the training time window are allowed, which
      prevents leakage from future time points.
    - production: use the cleaned natural sequences over the whole time window (still bounded
      by date_min/date_max).
    """
    date_s = (row.get("sample_collection_date", "") or "").strip()
    if not date_s:
        return False

    mode = getattr(args, "mode", "evaluation")
    if mode == "evaluation":
        return args.eval_train_start <= date_s <= args.eval_train_end
    if mode == "production":
        return True
    return False


def row_meets_hq_filter(row: Dict[str, str], args: argparse.Namespace) -> bool:
    if (row.get("sample_date_precision", "") or "").strip() != "day":
        return False
    date_s = (row.get("sample_collection_date", "") or "").strip()
    if not date_s:
        return False
    if not (args.date_min <= date_s <= args.date_max):
        return False
    if not is_human_host(row.get("host", "")):
        return False

    try:
        seq_len = int(row.get("sequence_length", "0") or 0)
        x_ratio = float(row.get("x_ratio", "1") or 1.0)
        nonstd = int(row.get("non_standard_aa_count", "0") or 0)
    except ValueError:
        return False

    if not (args.hq_min_len <= seq_len <= args.hq_max_len):
        return False
    if x_ratio > args.hq_max_x_ratio:
        return False
    if nonstd > 0:
        return False
    if not lineage_assigned(row.get("lineage", "")):
        return False
    return True


def lineage_bucket(lineage: str) -> str:
    s = (lineage or "").strip()
    if not s:
        return "lineage_unknown"
    sl = s.lower()
    if sl in {"unassigned", "unknown", "na", "null", "none", "-"}:
        return "lineage_unknown"
    return s


def year_month_of(date_s: str) -> str:
    if len(date_s) >= 7:
        return date_s[:7]
    return "unknown_month"


def reservoir_add(res: List[str], seen: int, item: str, cap: int, rng: random.Random) -> int:
    seen += 1
    if cap <= 0:
        return seen
    if len(res) < cap:
        res.append(item)
    else:
        j = rng.randint(1, seen)
        if j <= cap:
            res[j - 1] = item
    return seen


def write_fasta_by_id_sets(
    fasta_path: str,
    output_idset_map: Dict[str, set],
    progress_every: int,
) -> Dict[str, int]:
    handles = {p: open(p, "w", encoding="utf-8") for p in output_idset_map}
    written_counts = {p: 0 for p in output_idset_map}
    written_ids_map = {p: set() for p in output_idset_map}

    try:
        for i, (header, seq) in enumerate(stream_fasta(fasta_path), start=1):
            epi_ids = extract_epi_ids(header)
            epi = epi_ids[0] if epi_ids else ""
            if not epi:
                continue

            for out_path, id_set in output_idset_map.items():
                if epi in id_set and epi not in written_ids_map[out_path]:
                    handles[out_path].write(f">{header}\n")
                    # The output uniformly strips the terminal stop character '*'
                    s = normalize_sequence(seq, drop_terminal_stop=True)
                    for k in range(0, len(s), 80):
                        handles[out_path].write(s[k : k + 80] + "\n")
                    written_ids_map[out_path].add(epi)
                    written_counts[out_path] += 1

            if i % progress_every == 0:
                log(f"[write-fasta] scanned records={i:,}")
    finally:
        for h in handles.values():
            h.close()

    return written_counts


def cmd_sample_dapt(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)
    rng = random.Random(args.seed)

    clean_table = args.clean_table

    # pass1: count candidate samples per month
    month_counts = Counter()
    total_candidates = 0

    log("[sample-dapt] pass1 counting DAPT candidate samples")
    with open(clean_table, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if not row_meets_dapt_filter(row, args):
                continue
            if not row_meets_dapt_mode_window(row, args):
                continue
            total_candidates += 1
            ym = year_month_of(row.get("sample_collection_date", ""))
            month_counts[ym] += 1

    if total_candidates == 0:
        raise RuntimeError("DAPT candidate samples = 0; please check the filtering thresholds.")

    # frequency-aware quotas
    if total_candidates <= args.max_frequency_aware_samples:
        month_quota = dict(month_counts)
    else:
        month_quota = {}
        remaining = args.max_frequency_aware_samples
        months = sorted(month_counts.keys())
        # First allocate the integer part proportionally
        for m in months:
            q = int(args.max_frequency_aware_samples * month_counts[m] / total_candidates)
            month_quota[m] = q
            remaining -= q
        # Fill in the remainder by descending fractional part
        frac = []
        for m in months:
            val = args.max_frequency_aware_samples * month_counts[m] / total_candidates
            frac.append((val - int(val), m))
        frac.sort(reverse=True)
        for _, m in frac:
            if remaining <= 0:
                break
            month_quota[m] += 1
            remaining -= 1

    # pass2: frequency-aware per-month reservoir
    month_seen = defaultdict(int)
    month_res = defaultdict(list)

    log("[sample-dapt] pass2 building the frequency-aware sample")
    with open(clean_table, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if not row_meets_dapt_filter(row, args):
                continue
            if not row_meets_dapt_mode_window(row, args):
                continue
            epi = row.get("epi_isl_id", "")
            if not epi:
                continue
            ym = year_month_of(row.get("sample_collection_date", ""))
            cap = month_quota.get(ym, 0)
            month_seen[ym] = reservoir_add(month_res[ym], month_seen[ym], epi, cap, rng)

    freq_ids = []
    for m in sorted(month_res.keys()):
        freq_ids.extend(month_res[m])
    freq_ids = list(dict.fromkeys(freq_ids))

    # balanced: month + lineage strata
    log("[sample-dapt] building the balanced sample")
    strata_seen: Dict[Tuple[str, str], int] = defaultdict(int)
    strata_res: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    with open(clean_table, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if not row_meets_dapt_filter(row, args):
                continue
            if not row_meets_dapt_mode_window(row, args):
                continue
            epi = row.get("epi_isl_id", "")
            if not epi:
                continue
            ym = year_month_of(row.get("sample_collection_date", ""))
            lin = lineage_bucket(row.get("lineage", ""))
            key = (ym, lin)
            strata_seen[key] = reservoir_add(
                strata_res[key],
                strata_seen[key],
                epi,
                args.max_per_lineage_month,
                rng,
            )

    month_pool: Dict[str, List[str]] = defaultdict(list)
    for (ym, _lin), ids in strata_res.items():
        month_pool[ym].extend(ids)

    balanced_ids: List[str] = []
    for ym in sorted(month_pool.keys()):
        ids = list(dict.fromkeys(month_pool[ym]))
        if len(ids) > args.max_per_month:
            ids = rng.sample(ids, args.max_per_month)
        balanced_ids.extend(ids)

    balanced_ids = list(dict.fromkeys(balanced_ids))
    if len(balanced_ids) > args.max_balanced_samples:
        balanced_ids = rng.sample(balanced_ids, args.max_balanced_samples)

    # Write the ID files
    freq_id_path = os.path.join(out["splits"], "frequency_aware_ids.txt")
    bal_id_path = os.path.join(out["splits"], "balanced_ids.txt")

    with open(freq_id_path, "w", encoding="utf-8") as wf:
        for epi in sorted(freq_ids):
            wf.write(epi + "\n")

    with open(bal_id_path, "w", encoding="utf-8") as wf:
        for epi in sorted(balanced_ids):
            wf.write(epi + "\n")

    # FASTA output
    freq_fasta = os.path.join(out["fasta"], "02_clean_spike_dapt_frequency_aware.fasta")
    bal_fasta = os.path.join(out["fasta"], "01_clean_spike_dapt_balanced.fasta")

    log("[sample-dapt] writing the FASTA subsets")
    written = write_fasta_by_id_sets(
        args.fasta,
        {
            freq_fasta: set(freq_ids),
            bal_fasta: set(balanced_ids),
        },
        args.progress_every,
    )

    stats = {
        "mode": args.mode,
        "evaluation_train_window": {
            "start": args.eval_train_start,
            "end": args.eval_train_end,
        },
        "total_candidates": total_candidates,
        "frequency_aware_selected": len(freq_ids),
        "balanced_selected": len(balanced_ids),
        "frequency_aware_fasta_written": written.get(freq_fasta, 0),
        "balanced_fasta_written": written.get(bal_fasta, 0),
    }
    with open(os.path.join(out["reports"], "sample_dapt_stats.json"), "w", encoding="utf-8") as jf:
        json.dump(stats, jf, ensure_ascii=False, indent=2)

    log("[sample-dapt] done")


def classify_epoch(date_s: str, lineage: str) -> str:
    if not date_s:
        return "unknown"
    if date_s < "2021-11-01":
        return "pre_omicron"
    if date_s < "2023-01-01":
        return "omicron_early"

    lin = (lineage or "").strip()
    if lin.startswith("XBB") or lin.startswith("JN.1") or lin.startswith("XFG") or lin.startswith("NB.1.8.1"):
        return "xbb_jn1_xfg"
    return "xbb_jn1_xfg"


def cmd_time_split(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)

    train_ids = []
    valid_ids = []
    test_ids = []

    pre_omicron_ids = []
    omicron_early_ids = []
    xbb_jn1_xfg_ids = []

    table_path = os.path.join(out["tables"], "04_time_split_table.tsv")
    with open(table_path, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(["epi_isl_id", "sample_collection_date", "lineage", "split", "variant_epoch"])

        with open(args.clean_table, "r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if not row_meets_dapt_filter(row, args):
                    continue

                epi = row.get("epi_isl_id", "")
                d = row.get("sample_collection_date", "")
                lineage = row.get("lineage", "")

                if not epi or not d:
                    continue

                split = ""
                if args.train_start <= d <= args.train_end:
                    split = "train"
                    train_ids.append(epi)
                elif args.valid_start <= d <= args.valid_end:
                    split = "valid"
                    valid_ids.append(epi)
                elif args.test_start <= d <= args.test_end:
                    split = "test"
                    test_ids.append(epi)
                else:
                    continue

                epoch = classify_epoch(d, lineage)
                if epoch == "pre_omicron":
                    pre_omicron_ids.append(epi)
                elif epoch == "omicron_early":
                    omicron_early_ids.append(epi)
                elif epoch == "xbb_jn1_xfg":
                    xbb_jn1_xfg_ids.append(epi)

                writer.writerow([epi, d, lineage, split, epoch])

    def write_ids(path: str, ids: List[str]) -> None:
        with open(path, "w", encoding="utf-8") as wf:
            for epi in sorted(set(ids)):
                wf.write(epi + "\n")

    write_ids(os.path.join(out["splits"], "train_ids.txt"), train_ids)
    write_ids(os.path.join(out["splits"], "valid_ids.txt"), valid_ids)
    write_ids(os.path.join(out["splits"], "test_ids.txt"), test_ids)
    write_ids(os.path.join(out["splits"], "pre_omicron_ids.txt"), pre_omicron_ids)
    write_ids(os.path.join(out["splits"], "omicron_early_ids.txt"), omicron_early_ids)
    write_ids(os.path.join(out["splits"], "xbb_jn1_xfg_ids.txt"), xbb_jn1_xfg_ids)

    stats = {
        "train": len(set(train_ids)),
        "valid": len(set(valid_ids)),
        "test": len(set(test_ids)),
        "pre_omicron": len(set(pre_omicron_ids)),
        "omicron_early": len(set(omicron_early_ids)),
        "xbb_jn1_xfg": len(set(xbb_jn1_xfg_ids)),
    }
    with open(os.path.join(out["reports"], "time_split_stats.json"), "w", encoding="utf-8") as jf:
        json.dump(stats, jf, ensure_ascii=False, indent=2)

    log("[time-split] done")


def cmd_profile_variants(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)

    type_counts = Counter()
    week_total_by_country = {}
    variant_week = Counter()  # (week, variant) -> count
    variant_year = Counter()  # (year, variant) -> count
    aa_week = Counter()  # (week, aa_subst) -> count

    rows_total = 0
    bad_rows = 0

    with open(args.variants, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        headers = next(reader)
        col = detect_variants_columns(headers)

        for row in reader:
            rows_total += 1

            country = safe_get(row, col["country"])
            week = safe_get(row, col["week"])
            typ = safe_get(row, col["type"])
            val = safe_get(row, col["value"])

            try:
                count = int(float(safe_get(row, col["count"]) or "0"))
            except ValueError:
                bad_rows += 1
                continue

            total_field = safe_get(row, col["total_country_week"])
            total_val = None
            if total_field:
                try:
                    total_val = int(float(total_field))
                except ValueError:
                    total_val = None

            if not week or not typ:
                bad_rows += 1
                continue

            type_counts[typ] += 1

            if total_val is not None and country:
                key = (country, week)
                old = week_total_by_country.get(key)
                if old is None or total_val > old:
                    week_total_by_country[key] = total_val

            if typ == "Variant":
                variant_week[(week, val)] += count
                year = week[:4] if len(week) >= 4 else "unknown"
                variant_year[(year, val)] += count
            elif typ == "AA-Subst":
                aa_week[(week, val)] += count

            if rows_total % args.progress_every == 0:
                log(f"[profile-variants] rows={rows_total:,}")

    week_global_total = Counter()
    for (_country, week), total in week_total_by_country.items():
        week_global_total[week] += total

    # Emit the weekly summary
    weekly_path = os.path.join(out["tables"], "03_variant_weekly_summary.tsv")
    with open(weekly_path, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(["week", "type", "value", "count", "global_week_total", "frequency"])

        for (week, val), cnt in sorted(variant_week.items()):
            total = week_global_total.get(week, 0)
            freq = (cnt / total) if total > 0 else 0.0
            writer.writerow([week, "Variant", val, cnt, total, f"{freq:.8f}"])

        for (week, val), cnt in sorted(aa_week.items()):
            total = week_global_total.get(week, 0)
            freq = (cnt / total) if total > 0 else 0.0
            writer.writerow([week, "AA-Subst", val, cnt, total, f"{freq:.8f}"])

    # Emit the trend summary
    trend_path = os.path.join(out["reports"], "02_variants_trend_summary.tsv")
    by_year = defaultdict(list)
    for (year, var), cnt in variant_year.items():
        by_year[year].append((var, cnt))

    with open(trend_path, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(["year", "dominant_variant", "count"])
        for year in sorted(by_year.keys()):
            top_var, top_cnt = sorted(by_year[year], key=lambda x: x[1], reverse=True)[0]
            writer.writerow([year, top_var, top_cnt])

    stats = {
        "rows_total": rows_total,
        "bad_rows": bad_rows,
        "type_counts": dict(type_counts),
        "weeks": len(week_global_total),
        "weekly_summary": weekly_path,
        "trend_summary": trend_path,
    }
    with open(os.path.join(out["reports"], "variants_profile_stats.json"), "w", encoding="utf-8") as jf:
        json.dump(stats, jf, ensure_ascii=False, indent=2)

    log("[profile-variants] done")


def cmd_build_tree_subset(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)
    rng = random.Random(args.seed)

    strata_seen: Dict[Tuple[str, str, str], int] = defaultdict(int)
    strata_res: Dict[Tuple[str, str, str], List[Tuple[str, str, str, str]]] = defaultdict(list)

    with open(args.clean_table, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if not row_meets_hq_filter(row, args):
                continue

            epi = row.get("epi_isl_id", "")
            d = row.get("sample_collection_date", "")
            ym = year_month_of(d)
            region = row.get("region", "") or "region_unknown"
            lin = lineage_bucket(row.get("lineage", ""))

            key = (ym, region, lin)
            item = (epi, d, row.get("country", ""), lin)

            # reservoir on tuple list
            seen = strata_seen[key] + 1
            strata_seen[key] = seen
            arr = strata_res[key]
            cap = args.tree_max_per_stratum
            if len(arr) < cap:
                arr.append(item)
            else:
                j = rng.randint(1, seen)
                if j <= cap:
                    arr[j - 1] = item

    pool = []
    for key in sorted(strata_res.keys()):
        pool.extend(strata_res[key])

    if len(pool) > args.tree_max_samples:
        pool = rng.sample(pool, args.tree_max_samples)

    ids = sorted({x[0] for x in pool})

    subset_meta = os.path.join(out["tables"], "06_tree_subset_metadata.tsv")
    with open(subset_meta, "w", encoding="utf-8", newline="") as wf:
        writer = csv.writer(wf, delimiter="\t")
        writer.writerow(["epi_isl_id", "sample_collection_date", "country", "lineage"])
        for epi, d, country, lin in sorted(pool, key=lambda x: (x[1], x[2], x[3], x[0])):
            writer.writerow([epi, d, country, lin])

    subset_fasta = os.path.join(out["fasta"], "04_tree_subset.fasta")
    write_fasta_by_id_sets(args.fasta, {subset_fasta: set(ids)}, args.progress_every)

    log(f"[build-tree-subset] done: n={len(ids):,}")


def cmd_profile(args: argparse.Namespace) -> None:
    out = ensure_outdirs(args.outdir)

    # FASTA profile
    fasta_total = 0
    fasta_with_epi = 0
    fasta_no_epi = 0
    len_bins = Counter()
    x_bins = Counter()

    # Use sqlite for the unique EPI count, avoiding an oversized set
    db_path = os.path.join(out["temp"], "profile_tmp.sqlite")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = init_sqlite(db_path)
    conn.execute("CREATE TABLE epi (id TEXT PRIMARY KEY);")

    log("[profile] scanning FASTA")
    for i, (header, seq) in enumerate(stream_fasta(args.fasta), start=1):
        fasta_total += 1
        epi_ids = extract_epi_ids(header)
        if epi_ids:
            fasta_with_epi += 1
            conn.execute("INSERT OR IGNORE INTO epi VALUES (?)", (epi_ids[0],))
        else:
            fasta_no_epi += 1

        seq_len, x_count, x_ratio, nonstd, _has_nonstd, _hash = analyze_sequence(seq)
        _ = nonstd
        if seq_len < 1200:
            len_bins["lt1200"] += 1
        elif 1268 <= seq_len <= 1274:
            len_bins["1268_1274"] += 1
        else:
            len_bins["other"] += 1

        if x_ratio <= 0.01:
            x_bins["le_0.01"] += 1
        elif x_ratio <= 0.05:
            x_bins["0.01_0.05"] += 1
        else:
            x_bins["gt_0.05"] += 1

        if i % args.progress_every == 0:
            conn.commit()
            log(f"[profile] FASTA records={i:,}")

    conn.commit()
    fasta_unique_epi = conn.execute("SELECT COUNT(*) FROM epi").fetchone()[0]

    # metadata profile
    meta_rows = 0
    meta_epi_tokens = 0
    meta_source = Counter()
    meta_host = Counter()
    meta_date_precision = Counter()

    today = utc_today()

    log("[profile] scanning metadata")
    with open(args.metadata, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        headers = next(reader)
        col = detect_metadata_columns(headers)

        for row in reader:
            meta_rows += 1
            accession = safe_get(row, col["accession_id"])
            related = safe_get(row, col["related_id"])
            epi_ids = extract_epi_ids(f"{accession} {related}")
            meta_epi_tokens += len(set(epi_ids))

            source = safe_get(row, col["data_source"])
            host = safe_get(row, col["host"])
            sample_raw = safe_get(row, col["sample_collection_date"])
            submit = safe_get(row, col["submission_date"])
            _d, precision = parse_sample_date(sample_raw, submit, today)

            meta_source[source or "<EMPTY>"] += 1
            meta_host[host or "<EMPTY>"] += 1
            meta_date_precision[precision] += 1

            if meta_rows % args.progress_every == 0:
                log(f"[profile] metadata rows={meta_rows:,}")

    # variants profile
    variants_rows = 0
    variant_types = Counter()
    week_min = ""
    week_max = ""

    log("[profile] scanning variants")
    with open(args.variants, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        headers = next(reader)
        col = detect_variants_columns(headers)

        for row in reader:
            variants_rows += 1
            w = safe_get(row, col["week"])
            t = safe_get(row, col["type"])
            if w:
                if not week_min or w < week_min:
                    week_min = w
                if not week_max or w > week_max:
                    week_max = w
            if t:
                variant_types[t] += 1

            if variants_rows % args.progress_every == 0:
                log(f"[profile] variants rows={variants_rows:,}")

    profile = {
        "generated_at_utc": utc_now().isoformat(),
        "fasta": {
            "total_records": fasta_total,
            "records_with_epi_isl": fasta_with_epi,
            "records_without_epi_isl": fasta_no_epi,
            "unique_epi_isl": fasta_unique_epi,
            "length_bins": dict(len_bins),
            "x_ratio_bins": dict(x_bins),
        },
        "metadata": {
            "rows": meta_rows,
            "epi_token_count": meta_epi_tokens,
            "source_distribution": dict(meta_source),
            "host_distribution_top20": dict(meta_host.most_common(20)),
            "sample_date_precision_distribution": dict(meta_date_precision),
        },
        "variants": {
            "rows": variants_rows,
            "week_min": week_min,
            "week_max": week_max,
            "type_counts": dict(variant_types),
        },
    }

    out_json = os.path.join(out["reports"], "00_raw_data_profile.json")
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(profile, jf, ensure_ascii=False, indent=2)

    conn.close()
    log(f"[profile] done: {out_json}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SARS-CoV-2 Spike data cleaning and dataset construction script"
    )

    p.add_argument("--seed", type=int, default=42, help="random seed")
    p.add_argument("--progress-every", type=int, default=500000, help="log progress interval")

    sub = p.add_subparsers(dest="command", required=True)

    # profile
    s = sub.add_parser("profile", help="raw data profile")
    s.add_argument("--fasta", required=True)
    s.add_argument("--metadata", required=True)
    s.add_argument("--variants", required=True)
    s.add_argument("--outdir", required=True)
    s.set_defaults(func=cmd_profile)

    # clean-metadata
    s = sub.add_parser("clean-metadata", help="clean metadata")
    s.add_argument("--metadata", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--date-min", default="2019-12-01")
    s.add_argument("--date-max", default="2025-07-09")
    s.add_argument("--max-warning-examples", type=int, default=200)
    s.set_defaults(func=cmd_clean_metadata)

    # index-fasta
    s = sub.add_parser("index-fasta", help="build the FASTA index")
    s.add_argument("--fasta", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--out-index", default="")
    s.add_argument("--max-warning-examples", type=int, default=200)
    s.set_defaults(func=cmd_index_fasta)

    # build-clean
    s = sub.add_parser("build-clean", help="join + filtering statistics")
    s.add_argument("--fasta-index", required=True)
    s.add_argument("--metadata-clean", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--date-min", default="2019-12-01")
    s.add_argument("--date-max", default="2025-07-09")
    s.add_argument("--dapt-min-len", type=int, default=1200)
    s.add_argument("--dapt-max-x-ratio", type=float, default=0.05)
    s.add_argument("--hq-min-len", type=int, default=1268)
    s.add_argument("--hq-max-len", type=int, default=1274)
    s.add_argument("--hq-max-x-ratio", type=float, default=0.01)
    s.set_defaults(func=cmd_build_clean)

    # sample-dapt
    s = sub.add_parser("sample-dapt", help="build the DAPT sampling set")
    s.add_argument("--clean-table", required=True)
    s.add_argument("--fasta", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--date-min", default="2019-12-01")
    s.add_argument("--date-max", default="2025-07-09")
    s.add_argument("--dapt-min-len", type=int, default=1200)
    s.add_argument("--dapt-max-x-ratio", type=float, default=0.05)
    s.add_argument("--mode", choices=["evaluation", "production"], default="evaluation")
    s.add_argument("--eval-train-start", default="2019-12-01")
    s.add_argument("--eval-train-end", default="2022-12-31")
    s.add_argument("--max-frequency-aware-samples", type=int, default=2000000)
    s.add_argument("--max-balanced-samples", type=int, default=1000000)
    s.add_argument("--max-per-month", type=int, default=50000)
    s.add_argument("--max-per-lineage-month", type=int, default=5000)
    s.set_defaults(func=cmd_sample_dapt)

    # time-split
    s = sub.add_parser("time-split", help="build the time split")
    s.add_argument("--clean-table", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--date-min", default="2019-12-01")
    s.add_argument("--date-max", default="2025-07-09")
    s.add_argument("--dapt-min-len", type=int, default=1200)
    s.add_argument("--dapt-max-x-ratio", type=float, default=0.05)
    s.add_argument("--train-start", default="2019-12-01")
    s.add_argument("--train-end", default="2022-12-31")
    s.add_argument("--valid-start", default="2023-01-01")
    s.add_argument("--valid-end", default="2023-12-31")
    s.add_argument("--test-start", default="2024-01-01")
    s.add_argument("--test-end", default="2025-07-09")
    s.set_defaults(func=cmd_time_split)

    # profile-variants
    s = sub.add_parser("profile-variants", help="aggregate the variants trend")
    s.add_argument("--variants", required=True)
    s.add_argument("--outdir", required=True)
    s.set_defaults(func=cmd_profile_variants)

    # build-tree-subset
    s = sub.add_parser("build-tree-subset", help="build the tree-building subset")
    s.add_argument("--clean-table", required=True)
    s.add_argument("--fasta", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--date-min", default="2019-12-01")
    s.add_argument("--date-max", default="2025-07-09")
    s.add_argument("--hq-min-len", type=int, default=1268)
    s.add_argument("--hq-max-len", type=int, default=1274)
    s.add_argument("--hq-max-x-ratio", type=float, default=0.01)
    s.add_argument("--tree-max-samples", type=int, default=20000)
    s.add_argument("--tree-max-per-stratum", type=int, default=10)
    s.set_defaults(func=cmd_build_tree_subset)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    random.seed(args.seed)

    try:
        args.func(args)
    except KeyboardInterrupt:
        log("Interrupted: run cancelled by the user")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
