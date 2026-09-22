import csv
import json
import logging
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset

from .data import DEFAULT_ALLOWED_AA, normalize_sequence, qc_check_sequence
from .dms_scoring import infer_single_mutation_from_sequences, parse_single_mutation_text, to_rbd_local_position
from .metrics import summarize_regression_metrics
from .train_utils import ensure_dir


LOGGER = logging.getLogger(__name__)


@dataclass
class LabelStats:
    mean: float
    std: float
    count: int


def read_dms_rows(path: str) -> List[Dict[str, str]]:
    sep = "\t" if path.lower().endswith(".tsv") else ","
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            rows.append(row)
    return rows


def _build_column_map(dms_cfg: Dict[str, Any]) -> Dict[str, str]:
    return {
        "variant_id": str(dms_cfg.get("variant_id_column", "variant_id")),
        "target": str(dms_cfg.get("target_column", "target")),
        "wt_sequence": str(dms_cfg.get("wt_sequence_column", "wt_sequence")),
        "mutant_sequence": str(dms_cfg.get("mutant_sequence_column", "mutant_sequence")),
        "mutation": str(dms_cfg.get("mutation_column", "mutation")),
        "position": str(dms_cfg.get("position_column", "position")),
        "wt_aa": str(dms_cfg.get("wt_aa_column", "wt_aa")),
        "mut_aa": str(dms_cfg.get("mut_aa_column", "mut_aa")),
        "score": str(dms_cfg.get("score_column", "score")),
        "assay_name": str(dms_cfg.get("assay_name_column", "assay_name")),
        "phenotype": str(dms_cfg.get("phenotype_column", "phenotype")),
        "split": str(dms_cfg.get("split_column", "split")),
        "antibody_name": str(dms_cfg.get("antibody_name_column", "antibody_name")),
        "antibody_class": str(dms_cfg.get("antibody_class_column", "antibody_class")),
        "antibody_epitope": str(dms_cfg.get("antibody_epitope_column", "antibody_epitope")),
        "serum_or_donor_id": str(dms_cfg.get("serum_or_donor_id_column", "serum_or_donor_id")),
        "source_study": str(dms_cfg.get("source_study_column", "source_study")),
    }


def _normalize_split_name(name: str) -> Optional[str]:
    token = str(name or "").strip().lower()
    if token in {"train", "training"}:
        return "train"
    if token in {"valid", "val", "validation", "dev", "time_val"}:
        return "valid"
    if token in {"test", "heldout", "holdout"}:
        return "test"
    return None


def _read_split_files_or_single_table(cfg: Dict[str, Any]) -> Dict[str, List[Dict[str, str]]]:
    dms_cfg = cfg.get("dms", {})
    col_map = _build_column_map(dms_cfg)

    train_file = dms_cfg.get("train_file")
    valid_file = dms_cfg.get("valid_file")
    test_file = dms_cfg.get("test_file")
    dms_file = dms_cfg.get("dms_file")

    if train_file or valid_file or test_file:
        out = {}
        if train_file:
            out["train"] = read_dms_rows(str(train_file))
        if valid_file:
            out["valid"] = read_dms_rows(str(valid_file))
        if test_file:
            out["test"] = read_dms_rows(str(test_file))
        return out

    if not dms_file:
        raise ValueError(
            "No DMS train/valid/test file is configured. "
            "Set dms.train_file / dms.valid_file / dms.test_file or a single dms.dms_file with split column."
        )

    rows = read_dms_rows(str(dms_file))
    split_col = col_map["split"]
    if not rows:
        return {}
    if split_col not in rows[0]:
        raise ValueError(
            f"DMS file {dms_file} does not contain split column '{split_col}'. "
            "Provide explicit train_file / valid_file / test_file instead."
        )

    out: Dict[str, List[Dict[str, str]]] = {"train": [], "valid": [], "test": []}
    for row in rows:
        split_name = _normalize_split_name(row.get(split_col, ""))
        if split_name:
            out[split_name].append(row)
    return {k: v for k, v in out.items() if v}


def _safe_float(text: Any) -> Optional[float]:
    if text is None:
        return None
    s = str(text).strip()
    if s == "":
        return None
    try:
        return float(s)
    except Exception:
        return None


def _infer_local_position_from_row(
    row: Dict[str, str],
    col_map: Dict[str, str],
    coordinate_system: str,
    rbd_start_1based: int,
    wt_sequence: str,
) -> Optional[int]:
    pos_text = row.get(col_map["position"], "")
    if not pos_text:
        return None
    try:
        pos = int(str(pos_text).strip())
    except Exception:
        return None

    if pos <= len(wt_sequence):
        return pos
    return to_rbd_local_position(pos, coordinate_system=coordinate_system, rbd_start_1based=rbd_start_1based)


def _apply_single_mutation_to_wt(
    wt_sequence: str,
    row: Dict[str, str],
    col_map: Dict[str, str],
    coordinate_system: str,
    rbd_start_1based: int,
) -> Optional[str]:
    wt_seq = normalize_sequence(wt_sequence)
    if not wt_seq:
        return None

    mutation_spec = None
    mutation_text = (row.get(col_map["mutation"]) or "").strip()
    if mutation_text and "," not in mutation_text:
        mutation_spec = parse_single_mutation_text(mutation_text)

    if mutation_spec is None and row.get(col_map["position"]) and row.get(col_map["wt_aa"]) and row.get(col_map["mut_aa"]):
        local_pos = _infer_local_position_from_row(
            row=row,
            col_map=col_map,
            coordinate_system=coordinate_system,
            rbd_start_1based=rbd_start_1based,
            wt_sequence=wt_seq,
        )
        if local_pos is not None:
            mutation_spec = type(
                "MutationSpec",
                (),
                {
                    "position_1based": int(local_pos),
                    "wt_aa": str(row[col_map["wt_aa"]]).strip().upper(),
                    "mut_aa": str(row[col_map["mut_aa"]]).strip().upper(),
                },
            )()

    if mutation_spec is None:
        return None
    if mutation_spec.position_1based < 1 or mutation_spec.position_1based > len(wt_seq):
        return None

    seq_chars = list(wt_seq)
    seq_chars[mutation_spec.position_1based - 1] = mutation_spec.mut_aa
    return "".join(seq_chars)


def _build_input_sequence(
    row: Dict[str, str],
    col_map: Dict[str, str],
    coordinate_system: str,
    rbd_start_1based: int,
) -> Tuple[Optional[str], str]:
    mutant_sequence = normalize_sequence(row.get(col_map["mutant_sequence"], "") or "")
    if mutant_sequence:
        return mutant_sequence, "mutant_sequence"

    wt_sequence = normalize_sequence(row.get(col_map["wt_sequence"], "") or "")
    if not wt_sequence:
        return None, "no_sequence"

    built = _apply_single_mutation_to_wt(
        wt_sequence=wt_sequence,
        row=row,
        col_map=col_map,
        coordinate_system=coordinate_system,
        rbd_start_1based=rbd_start_1based,
    )
    if built:
        return built, "built_from_wt_plus_mutation"

    inferred = infer_single_mutation_from_sequences(wt_sequence, mutant_sequence) if mutant_sequence else None
    if inferred is not None:
        return mutant_sequence, "mutant_sequence_inferred"

    return None, "unable_to_build_sequence"


def _derive_variant_id(row: Dict[str, str], col_map: Dict[str, str], split_name: str, idx: int) -> str:
    for key in ["variant_id", "mutation"]:
        val = (row.get(col_map[key], "") or "").strip()
        if val:
            return val
    return f"{split_name}_{idx}"


def _prepare_rows_for_split(
    raw_rows: Iterable[Dict[str, str]],
    split_name: str,
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    dms_cfg = cfg.get("dms", {})
    data_cfg = cfg.get("data", {})
    col_map = _build_column_map(dms_cfg)

    coordinate_system = str(dms_cfg.get("coordinate_system", "spike_1based"))
    rbd_start_1based = int(data_cfg.get("rbd_start_1based", 319))
    allowed_aa = set(str(dms_cfg.get("allowed_aa", "")) or "") or DEFAULT_ALLOWED_AA
    max_x_fraction = float(dms_cfg.get("max_x_fraction", 1.0))
    min_length = int(dms_cfg.get("min_length", 0))
    max_length_cfg = dms_cfg.get("max_sequence_length", dms_cfg.get("max_length", 10000))
    try:
        max_length = int(max_length_cfg)
    except Exception:
        max_length = 10000

    prepared: List[Dict[str, Any]] = []
    counters = Counter()

    for idx, row in enumerate(raw_rows, start=1):
        score = _safe_float(row.get(col_map["score"]))
        if score is None:
            counters["skip_missing_score"] += 1
            continue

        assay_name = (row.get(col_map["assay_name"], "") or "").strip()
        if not assay_name:
            counters["skip_missing_assay_name"] += 1
            continue

        sequence, sequence_source = _build_input_sequence(
            row=row,
            col_map=col_map,
            coordinate_system=coordinate_system,
            rbd_start_1based=rbd_start_1based,
        )
        if not sequence:
            counters[f"skip_sequence:{sequence_source}"] += 1
            continue

        qc = qc_check_sequence(
            sequence=sequence,
            allowed_aa=allowed_aa,
            max_x_fraction=max_x_fraction,
            min_length=min_length,
            max_length=max_length,
        )
        if not qc.passed:
            counters[f"skip_qc:{qc.reason}"] += 1
            continue

        prepared.append(
            {
                "split": split_name,
                "variant_id": _derive_variant_id(row, col_map=col_map, split_name=split_name, idx=idx),
                "target": (row.get(col_map["target"], "") or "").strip(),
                "sequence": sequence,
                "sequence_source": sequence_source,
                "score": float(score),
                "assay_name": assay_name,
                "phenotype": (row.get(col_map["phenotype"], "") or "").strip(),
                "mutation": (row.get(col_map["mutation"], "") or "").strip(),
                "position": (row.get(col_map["position"], "") or "").strip(),
                "wt_aa": (row.get(col_map["wt_aa"], "") or "").strip(),
                "mut_aa": (row.get(col_map["mut_aa"], "") or "").strip(),
                "antibody_name": (row.get(col_map["antibody_name"], "") or "").strip(),
                "antibody_class": (row.get(col_map["antibody_class"], "") or "").strip(),
                "antibody_epitope": (row.get(col_map["antibody_epitope"], "") or "").strip(),
                "serum_or_donor_id": (row.get(col_map["serum_or_donor_id"], "") or "").strip(),
                "source_study": (row.get(col_map["source_study"], "") or "").strip(),
                "coordinate_system": coordinate_system,
            }
        )
        counters["kept"] += 1

    return prepared, {"split": split_name, "counters": dict(counters)}


def build_assay_vocab(train_rows: List[Dict[str, Any]]) -> Dict[str, int]:
    assay_names = sorted({row["assay_name"] for row in train_rows})
    return {name: idx for idx, name in enumerate(assay_names)}


def compute_label_stats(train_rows: List[Dict[str, Any]], assay_to_id: Dict[str, int]) -> Dict[str, LabelStats]:
    grouped: Dict[str, List[float]] = defaultdict(list)
    for row in train_rows:
        grouped[row["assay_name"]].append(float(row["score"]))

    stats = {}
    for assay_name, values in grouped.items():
        mean_val = sum(values) / max(len(values), 1)
        if len(values) > 1:
            var = sum((x - mean_val) ** 2 for x in values) / len(values)
            std_val = math.sqrt(max(var, 1e-12))
        else:
            std_val = 1.0
        if std_val < 1e-8:
            std_val = 1.0
        stats[assay_name] = LabelStats(mean=float(mean_val), std=float(std_val), count=len(values))
    return stats


def attach_assay_ids_and_labels(
    rows_by_split: Dict[str, List[Dict[str, Any]]],
    assay_to_id: Dict[str, int],
    label_stats: Dict[str, LabelStats],
    normalize_labels_by_assay: bool,
    drop_unknown_eval_assays: bool = True,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    report: Dict[str, Any] = {"dropped_unknown_assays": {}, "split_sizes": {}}

    for split_name, rows in rows_by_split.items():
        new_rows: List[Dict[str, Any]] = []
        dropped = Counter()
        for row in rows:
            assay_name = row["assay_name"]
            if assay_name not in assay_to_id:
                dropped[assay_name] += 1
                if drop_unknown_eval_assays:
                    continue
                assay_to_id[assay_name] = len(assay_to_id)

            assay_id = assay_to_id[assay_name]
            stats = label_stats.get(assay_name, LabelStats(mean=0.0, std=1.0, count=0))
            row = dict(row)
            row["assay_id"] = int(assay_id)
            row["score_raw"] = float(row["score"])
            if normalize_labels_by_assay:
                row["label"] = (float(row["score"]) - stats.mean) / stats.std
            else:
                row["label"] = float(row["score"])
            new_rows.append(row)
        out[split_name] = new_rows
        report["dropped_unknown_assays"][split_name] = dict(dropped)
        report["split_sizes"][split_name] = len(new_rows)
    return out, report


def infer_dms_max_length(
    rows: List[Dict[str, Any]],
    add_special_tokens: int = 2,
    default_value: int = 256,
    cap_value: int = 1024,
) -> int:
    if not rows:
        return default_value
    max_len = max(len(row["sequence"]) for row in rows)
    return min(max_len + add_special_tokens, cap_value)


class DmsSftDataset(Dataset):
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        tokenizer,
        max_length: int,
        truncation: bool = True,
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation = truncation
        sequences = [row["sequence"] for row in rows]
        self.encodings = tokenizer(
            sequences,
            padding=False,
            truncation=truncation,
            max_length=max_length,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {k: self.encodings[k][idx] for k in self.encodings.keys()}
        row = self.rows[idx]
        item["labels"] = float(row["label"])
        item["assay_id"] = int(row["assay_id"])
        return item


class DmsSftCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        encoded_features = []
        for feature in features:
            encoded_features.append(
                {
                    "input_ids": feature["input_ids"],
                    "attention_mask": feature.get("attention_mask"),
                }
            )
        batch = self.tokenizer.pad(encoded_features, return_tensors="pt")
        batch["labels"] = torch.tensor([float(x["labels"]) for x in features], dtype=torch.float32)
        batch["assay_id"] = torch.tensor([int(x["assay_id"]) for x in features], dtype=torch.long)
        return batch


class DmsMultiAssayRegressor(nn.Module):
    supports_gradient_checkpointing = True

    def __init__(
        self,
        backbone_model: nn.Module,
        num_assays: int,
        hidden_size: int,
        head_dropout: float = 0.1,
        loss_type: str = "mse",
        pooling: str = "cls",
    ):
        super().__init__()
        self.backbone_model = backbone_model
        self.hidden_size = int(hidden_size)
        self.num_assays = int(num_assays)
        self.pooling = str(pooling)
        self.loss_type = str(loss_type).lower()
        self.dropout = nn.Dropout(float(head_dropout))
        self.assay_heads = nn.ModuleList([nn.Linear(self.hidden_size, 1) for _ in range(self.num_assays)])

    @property
    def config(self):
        return getattr(self.backbone_model, "config", None)

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(getattr(self.backbone_model, "is_gradient_checkpointing", False))

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None) -> None:
        if hasattr(self.backbone_model, "gradient_checkpointing_enable"):
            if gradient_checkpointing_kwargs is None:
                self.backbone_model.gradient_checkpointing_enable()
            else:
                self.backbone_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
                )

    def gradient_checkpointing_disable(self) -> None:
        if hasattr(self.backbone_model, "gradient_checkpointing_disable"):
            self.backbone_model.gradient_checkpointing_disable()

    def _pool_hidden(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if self.pooling == "cls":
            return hidden_states[:, 0, :]
        if self.pooling == "mean":
            if attention_mask is None:
                return hidden_states.mean(dim=1)
            mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            denom = mask.sum(dim=1).clamp(min=1.0)
            return (hidden_states * mask).sum(dim=1) / denom
        raise ValueError(f"Unsupported pooling: {self.pooling}")

    def _compute_loss(self, predictions: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return nn.functional.mse_loss(predictions, labels)
        if self.loss_type == "l1":
            return nn.functional.l1_loss(predictions, labels)
        if self.loss_type == "huber":
            return nn.functional.huber_loss(predictions, labels)
        raise ValueError(f"Unsupported loss_type: {self.loss_type}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        assay_id: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.backbone_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states[-1]
        pooled = self._pool_hidden(hidden_states, attention_mask=attention_mask)
        pooled = self.dropout(pooled)

        all_logits = torch.stack([head(pooled).squeeze(-1) for head in self.assay_heads], dim=1)
        if assay_id is None:
            raise ValueError("assay_id is required for DMS multitask forward.")
        logits = all_logits.gather(1, assay_id.unsqueeze(1)).squeeze(1)

        loss = None
        if labels is not None:
            loss = self._compute_loss(logits, labels)
            # Each batch may contain only a subset of assay IDs. Keep every
            # assay head in the DDP autograd graph without changing the loss.
            loss = loss + all_logits.sum() * 0.0
        return {"loss": loss, "logits": logits}


def build_dms_splits(
    cfg: Dict[str, Any],
    tokenizer,
    max_length: Optional[int] = None,
) -> Tuple[Dict[str, DmsSftDataset], Dict[str, Any]]:
    dms_cfg = cfg.get("dms", {})
    raw_by_split = _read_split_files_or_single_table(cfg)

    prepared_by_split: Dict[str, List[Dict[str, Any]]] = {}
    prep_reports: Dict[str, Any] = {}
    for split_name, rows in raw_by_split.items():
        prepared, rep = _prepare_rows_for_split(rows, split_name=split_name, cfg=cfg)
        prepared_by_split[split_name] = prepared
        prep_reports[split_name] = rep

    if "train" not in prepared_by_split or not prepared_by_split["train"]:
        raise ValueError("No usable DMS training rows after preprocessing.")

    assay_to_id = build_assay_vocab(prepared_by_split["train"])
    label_stats = compute_label_stats(prepared_by_split["train"], assay_to_id=assay_to_id)
    prepared_by_split, attach_report = attach_assay_ids_and_labels(
        rows_by_split=prepared_by_split,
        assay_to_id=assay_to_id,
        label_stats=label_stats,
        normalize_labels_by_assay=bool(dms_cfg.get("normalize_labels_by_assay", True)),
        drop_unknown_eval_assays=bool(dms_cfg.get("drop_unknown_eval_assays", True)),
    )

    if max_length is None:
        max_length_cfg = dms_cfg.get("max_length", "auto")
        if isinstance(max_length_cfg, str) and max_length_cfg.lower() == "auto":
            max_length = infer_dms_max_length(prepared_by_split["train"])
        else:
            max_length = int(max_length_cfg)

    datasets = {
        split_name: DmsSftDataset(
            rows=rows,
            tokenizer=tokenizer,
            max_length=max_length,
            truncation=bool(dms_cfg.get("truncation", True)),
        )
        for split_name, rows in prepared_by_split.items()
    }

    summary = {
        "column_map": _build_column_map(dms_cfg),
        "preprocess_reports": prep_reports,
        "attach_report": attach_report,
        "assay_to_id": assay_to_id,
        "assay_counts_train": dict(Counter(row["assay_name"] for row in prepared_by_split["train"])),
        "phenotype_counts_train": dict(Counter((row.get("phenotype") or "__NA__") for row in prepared_by_split["train"])),
        "label_stats": {
            assay: {"mean": stats.mean, "std": stats.std, "count": stats.count}
            for assay, stats in label_stats.items()
        },
        "max_length": max_length,
        "split_sizes": {split_name: len(rows) for split_name, rows in prepared_by_split.items()},
    }
    return datasets, summary


def build_dms_eval_dataset(
    cfg: Dict[str, Any],
    tokenizer,
    eval_file: str,
    split_name: str,
    assay_to_id: Dict[str, int],
    label_stats: Dict[str, LabelStats],
    max_length: Optional[int] = None,
) -> Tuple[DmsSftDataset, Dict[str, Any]]:
    dms_cfg = cfg.get("dms", {})
    rows = read_dms_rows(eval_file)
    prepared, prep_report = _prepare_rows_for_split(rows, split_name=split_name, cfg=cfg)
    attached, attach_report = attach_assay_ids_and_labels(
        rows_by_split={split_name: prepared},
        assay_to_id=dict(assay_to_id),
        label_stats=label_stats,
        normalize_labels_by_assay=bool(dms_cfg.get("normalize_labels_by_assay", True)),
        drop_unknown_eval_assays=bool(dms_cfg.get("drop_unknown_eval_assays", True)),
    )
    prepared_rows = attached[split_name]

    if max_length is None:
        max_length_cfg = dms_cfg.get("max_length", "auto")
        if isinstance(max_length_cfg, str) and max_length_cfg.lower() == "auto":
            max_length = infer_dms_max_length(prepared_rows)
        else:
            max_length = int(max_length_cfg)

    dataset = DmsSftDataset(
        rows=prepared_rows,
        tokenizer=tokenizer,
        max_length=max_length,
        truncation=bool(dms_cfg.get("truncation", True)),
    )
    summary = {
        "preprocess_report": prep_report,
        "attach_report": attach_report,
        "max_length": max_length,
        "num_rows": len(prepared_rows),
    }
    return dataset, summary


def _inverse_transform_predictions(
    preds: List[float],
    assay_ids: List[int],
    id_to_assay: List[str],
    label_stats: Dict[str, LabelStats],
    normalize_labels_by_assay: bool,
) -> List[float]:
    out = []
    for pred, assay_id in zip(preds, assay_ids):
        if not normalize_labels_by_assay:
            out.append(float(pred))
            continue
        assay_name = id_to_assay[int(assay_id)]
        stats = label_stats.get(assay_name, LabelStats(mean=0.0, std=1.0, count=0))
        out.append(float(pred) * stats.std + stats.mean)
    return out


def evaluate_dms_dataset(
    model: nn.Module,
    dataset: DmsSftDataset,
    tokenizer,
    assay_to_id: Dict[str, int],
    label_stats: Dict[str, LabelStats],
    normalize_labels_by_assay: bool,
    batch_size: int,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    collator = DmsSftCollator(tokenizer)
    id_to_assay = [None] * len(assay_to_id)
    for assay_name, idx in assay_to_id.items():
        id_to_assay[idx] = assay_name

    device_obj = torch.device(device) if device is not None else None
    was_training = model.training
    model.eval()
    if device_obj is not None:
        model.to(device_obj)

    pred_norm: List[float] = []
    assay_ids: List[int] = []
    y_true_raw: List[float] = []
    prediction_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            items = [dataset[i] for i in range(start, end)]
            batch = collator(items)
            if device_obj is not None:
                batch = {k: v.to(device_obj) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                assay_id=batch["assay_id"],
                labels=None,
            )
            pred_norm.extend(outputs["logits"].detach().cpu().tolist())
            assay_ids.extend(batch["assay_id"].detach().cpu().tolist())

            for row in dataset.rows[start:end]:
                y_true_raw.append(float(row["score_raw"]))

    pred_raw = _inverse_transform_predictions(
        preds=pred_norm,
        assay_ids=assay_ids,
        id_to_assay=id_to_assay,
        label_stats=label_stats,
        normalize_labels_by_assay=normalize_labels_by_assay,
    )

    overall = summarize_regression_metrics(y_true_raw, pred_raw) if y_true_raw else {}
    overall["n_samples"] = float(len(y_true_raw))
    overall["mse"] = (
        float(sum((p - y) ** 2 for p, y in zip(pred_raw, y_true_raw)) / max(len(y_true_raw), 1))
        if y_true_raw
        else float("nan")
    )
    overall["mae"] = (
        float(sum(abs(p - y) for p, y in zip(pred_raw, y_true_raw)) / max(len(y_true_raw), 1))
        if y_true_raw
        else float("nan")
    )

    by_assay_true: Dict[str, List[float]] = defaultdict(list)
    by_assay_pred: Dict[str, List[float]] = defaultdict(list)
    by_phenotype_true: Dict[str, List[float]] = defaultdict(list)
    by_phenotype_pred: Dict[str, List[float]] = defaultdict(list)
    by_target_true: Dict[str, List[float]] = defaultdict(list)
    by_target_pred: Dict[str, List[float]] = defaultdict(list)

    for idx, row in enumerate(dataset.rows):
        assay_name = row["assay_name"]
        phenotype = row.get("phenotype") or "__NA__"
        target = row.get("target") or "__NA__"
        y = float(row["score_raw"])
        p = float(pred_raw[idx])
        by_assay_true[assay_name].append(y)
        by_assay_pred[assay_name].append(p)
        by_phenotype_true[phenotype].append(y)
        by_phenotype_pred[phenotype].append(p)
        by_target_true[target].append(y)
        by_target_pred[target].append(p)
        prediction_rows.append(
            {
                "variant_id": row["variant_id"],
                "target": target,
                "assay_name": assay_name,
                "phenotype": phenotype,
                "mutation": row.get("mutation", ""),
                "position": row.get("position", ""),
                "score_true": y,
                "score_pred": p,
                "antibody_name": row.get("antibody_name", ""),
                "serum_or_donor_id": row.get("serum_or_donor_id", ""),
                "source_study": row.get("source_study", ""),
            }
        )

    by_assay = {}
    for assay_name, values in by_assay_true.items():
        metrics = summarize_regression_metrics(values, by_assay_pred[assay_name]) if values else {}
        metrics["n_samples"] = float(len(values))
        by_assay[assay_name] = metrics

    by_phenotype = {}
    for phenotype, values in by_phenotype_true.items():
        metrics = summarize_regression_metrics(values, by_phenotype_pred[phenotype]) if values else {}
        metrics["n_samples"] = float(len(values))
        by_phenotype[phenotype] = metrics

    by_target = {}
    for target, values in by_target_true.items():
        metrics = summarize_regression_metrics(values, by_target_pred[target]) if values else {}
        metrics["n_samples"] = float(len(values))
        by_target[target] = metrics

    if was_training:
        model.train()

    return {
        "overall": overall,
        "by_assay": by_assay,
        "by_phenotype": by_phenotype,
        "by_target": by_target,
        "prediction_rows": prediction_rows,
    }


def save_prediction_rows(rows: List[Dict[str, Any]], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    fieldnames = list(rows[0].keys()) if rows else ["variant_id", "score_true", "score_pred"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_dms_sft_head_artifacts(
    model: DmsMultiAssayRegressor,
    output_dir: str,
    assay_to_id: Dict[str, int],
    label_stats: Dict[str, LabelStats],
    normalize_labels_by_assay: bool,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    ensure_dir(output_dir)
    head_path = os.path.join(output_dir, "dms_sft_head.pt")
    assay_vocab_path = os.path.join(output_dir, "dms_sft_assays.json")

    torch.save(
        {
            "assay_head_state_dict": model.assay_heads.state_dict(),
            "hidden_size": model.hidden_size,
            "num_assays": model.num_assays,
            "pooling": model.pooling,
            "loss_type": model.loss_type,
        },
        head_path,
    )
    with open(assay_vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "assay_to_id": assay_to_id,
                "normalize_labels_by_assay": normalize_labels_by_assay,
                "label_stats": {
                    assay: {"mean": stats.mean, "std": stats.std, "count": stats.count}
                    for assay, stats in label_stats.items()
                },
                "extra_metadata": extra_metadata or {},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return {"head_path": head_path, "assay_vocab_path": assay_vocab_path}


def load_dms_sft_head_artifacts(model_dir: str) -> Dict[str, Any]:
    head_path = os.path.join(model_dir, "dms_sft_head.pt")
    assay_vocab_path = os.path.join(model_dir, "dms_sft_assays.json")
    if not os.path.exists(head_path):
        raise FileNotFoundError(f"DMS SFT head file not found: {head_path}")
    if not os.path.exists(assay_vocab_path):
        raise FileNotFoundError(f"DMS SFT assay vocab file not found: {assay_vocab_path}")

    payload = torch.load(head_path, map_location="cpu")
    with open(assay_vocab_path, "r", encoding="utf-8") as f:
        assay_info = json.load(f)
    return {
        "head_state": payload,
        "assay_info": assay_info,
        "head_path": head_path,
        "assay_vocab_path": assay_vocab_path,
    }
