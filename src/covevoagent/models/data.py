import csv
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, Generator, Iterable, List, Optional, Sequence, Tuple

LOGGER = logging.getLogger(__name__)
EPI_ID_PATTERN = re.compile(r"EPI_ISL_\d+")
DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")
DEFAULT_ALLOWED_AA = set("ACDEFGHIKLMNPQRSTVWYX")


@dataclass
class QCResult:
    passed: bool
    reason: Optional[str]
    x_fraction: float
    length: int


@dataclass
class FieldMapping:
    sequence_id: str
    sequence: str
    date: Optional[str] = None
    lineage: Optional[str] = None
    country: Optional[str] = None
    region: Optional[str] = None
    split: Optional[str] = None
    protein_region: Optional[str] = None


def iter_fasta(path: str) -> Generator[Tuple[str, str], None, None]:
    header = None
    seq_chunks: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq_chunks)
                header = line[1:]
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if header is not None:
            yield header, "".join(seq_chunks)


def iter_fasta_headers(path: str) -> Generator[str, None, None]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            if raw_line.startswith(">"):
                yield raw_line[1:].strip()


def extract_epi_isl_id(header: str) -> Optional[str]:
    m = EPI_ID_PATTERN.search(header)
    if m:
        return m.group(0)
    return None


def fallback_sequence_id_from_header(header: str) -> str:
    token = header.split()[0]
    return token.split("|")[0]


def parse_header_date(header: str) -> Optional[str]:
    m = DATE_PATTERN.search(header)
    return m.group(1) if m else None


def normalize_sequence(seq: str) -> str:
    return re.sub(r"\s+", "", seq.upper())


def extract_rbd_by_coordinates(sequence: str, start_1based: int, end_1based: int) -> Optional[str]:
    if start_1based < 1 or end_1based < start_1based:
        raise ValueError(f"Invalid coordinates start={start_1based} end={end_1based}")
    if len(sequence) < end_1based:
        return None
    return sequence[start_1based - 1 : end_1based]


def qc_check_sequence(
    sequence: str,
    allowed_aa: Sequence[str] | set[str] = DEFAULT_ALLOWED_AA,
    max_x_fraction: float = 1.0,
    min_length: int = 0,
    max_length: int = 10_000,
) -> QCResult:
    seq = normalize_sequence(sequence)
    if not seq:
        return QCResult(False, "empty_sequence", x_fraction=math.nan, length=0)

    aa_set = set(allowed_aa)
    illegal = [aa for aa in seq if aa not in aa_set]
    if illegal:
        return QCResult(False, f"illegal_aa:{sorted(set(illegal))}", x_fraction=math.nan, length=len(seq))

    x_count = seq.count("X")
    x_fraction = x_count / len(seq)
    if x_fraction > max_x_fraction:
        return QCResult(False, "x_fraction_exceed", x_fraction=x_fraction, length=len(seq))

    if len(seq) < min_length:
        return QCResult(False, "too_short", x_fraction=x_fraction, length=len(seq))
    if len(seq) > max_length:
        return QCResult(False, "too_long", x_fraction=x_fraction, length=len(seq))

    return QCResult(True, None, x_fraction=x_fraction, length=len(seq))


def read_id_file(path: Optional[str], max_lines: Optional[int] = None) -> set[str]:
    ids = set()
    if not path:
        return ids
    if not os.path.exists(path):
        raise FileNotFoundError(f"ID file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            token = line.strip()
            if token:
                ids.add(token)
            if max_lines is not None and i >= max_lines:
                break
    return ids


def _infer_sep(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".tsv"):
        return "\t"
    return ","


def stream_tabular_rows(path: str) -> Generator[Dict[str, str], None, None]:
    sep = _infer_sep(path)
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            yield row


def read_header(path: str) -> List[str]:
    sep = _infer_sep(path)
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=sep)
        try:
            return next(reader)
        except StopIteration:
            return []


def resolve_column_name(
    available: Iterable[str],
    preferred: Optional[str],
    candidates: Sequence[str],
    required: bool,
    field_alias: str,
) -> Optional[str]:
    cols = list(available)
    cols_lower_map = {c.lower(): c for c in cols}

    search_list: List[str] = []
    if preferred:
        search_list.append(preferred)
    search_list.extend(candidates)

    for item in search_list:
        if item in cols:
            return item
        lower = item.lower()
        if lower in cols_lower_map:
            return cols_lower_map[lower]

    if required:
        raise ValueError(
            f"Required field '{field_alias}' not found. "
            f"preferred={preferred}, candidates={list(candidates)}, available={cols}"
        )
    return None


def build_data_collator(tokenizer, mlm_probability: float = 0.15):
    from transformers import DataCollatorForLanguageModeling

    return DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
    )


def infer_max_length_from_tsv(
    tsv_path: str,
    sequence_column: str = "sequence",
    add_special_tokens: int = 2,
    default_value: int = 256,
    cap_value: int = 1024,
) -> int:
    if not os.path.exists(tsv_path):
        LOGGER.warning("TSV for max_length inference does not exist: %s", tsv_path)
        return default_value

    max_len = 0
    with open(tsv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames or sequence_column not in reader.fieldnames:
            LOGGER.warning(
                "Column '%s' not found in %s. Use default max_length=%d",
                sequence_column,
                tsv_path,
                default_value,
            )
            return default_value
        for row in reader:
            seq = normalize_sequence(row.get(sequence_column, ""))
            if seq:
                max_len = max(max_len, len(seq))

    if max_len == 0:
        return default_value
    return min(max_len + add_special_tokens, cap_value)


def load_hf_tsv_dataset(path: str, split_name: str = "train"):
    import datasets

    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    dataset = datasets.load_dataset("csv", data_files={split_name: path}, delimiter="\t")[split_name]
    return dataset


def build_tokenize_fn(tokenizer, max_length: int, sequence_column: str = "sequence", truncation: bool = True):
    def _fn(batch):
        return tokenizer(
            batch[sequence_column],
            padding=False,
            truncation=truncation,
            max_length=max_length,
            return_special_tokens_mask=True,
        )

    return _fn


def parse_split_from_id(
    sequence_id: str,
    train_ids: set[str],
    valid_ids: set[str],
    test_ids: set[str],
) -> Optional[str]:
    if sequence_id in train_ids:
        return "train"
    if sequence_id in valid_ids:
        return "time_val"
    if sequence_id in test_ids:
        return "test"
    return None
