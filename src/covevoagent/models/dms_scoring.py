import csv
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from .metrics import summarize_regression_metrics


LOGGER = logging.getLogger(__name__)
SINGLE_MUT_RE = re.compile(r"^([A-Z])([0-9]+)([A-Z])$")


@dataclass
class MutationSpec:
    wt_aa: str
    position_1based: int
    mut_aa: str


def parse_single_mutation_text(mutation: str) -> Optional[MutationSpec]:
    if mutation is None:
        return None
    mutation = mutation.strip()
    m = SINGLE_MUT_RE.match(mutation)
    if not m:
        return None
    return MutationSpec(wt_aa=m.group(1), position_1based=int(m.group(2)), mut_aa=m.group(3))


def infer_single_mutation_from_sequences(wt_sequence: str, mutant_sequence: str) -> Optional[MutationSpec]:
    if len(wt_sequence) != len(mutant_sequence):
        return None
    diffs: List[Tuple[int, str, str]] = []
    for i, (w, m) in enumerate(zip(wt_sequence, mutant_sequence), start=1):
        if w != m:
            diffs.append((i, w, m))
    if len(diffs) != 1:
        return None
    pos, wt_aa, mut_aa = diffs[0]
    return MutationSpec(wt_aa=wt_aa, position_1based=pos, mut_aa=mut_aa)


def to_rbd_local_position(position: int, coordinate_system: str, rbd_start_1based: int = 319) -> int:
    if coordinate_system == "rbd_local_1based":
        return position
    if coordinate_system == "spike_1based":
        return position - rbd_start_1based + 1
    raise ValueError(f"Unsupported coordinate_system: {coordinate_system}")


def _aa_token_id(tokenizer, aa: str) -> int:
    tok_id = tokenizer.convert_tokens_to_ids(aa)
    if tok_id is None or tok_id == tokenizer.unk_token_id:
        raise ValueError(f"Amino-acid token '{aa}' is not recognized by tokenizer.")
    return int(tok_id)


def score_single_mutation_pllr(
    model,
    tokenizer,
    sequence: str,
    mutation: MutationSpec,
    device: Optional[str] = None,
) -> float:
    sequence = sequence.strip().upper()
    if mutation.position_1based < 1 or mutation.position_1based > len(sequence):
        raise ValueError(
            f"Mutation position {mutation.position_1based} out of sequence length {len(sequence)}"
        )
    seq_wt = sequence[mutation.position_1based - 1]
    if seq_wt != mutation.wt_aa:
        LOGGER.warning(
            "WT AA mismatch at position %d: sequence=%s mutation=%s",
            mutation.position_1based,
            seq_wt,
            mutation.wt_aa,
        )

    encoded = tokenizer(sequence, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")

    token_index = mutation.position_1based  # index 0 is <cls> for ESM tokenizer.
    if token_index >= input_ids.shape[1] - 1:
        raise ValueError(
            "Token index out of bound. This may indicate tokenizer behavior differs from expected "
            "(ESM should add <cls> and <eos>)."
        )

    masked = input_ids.clone()
    masked[0, token_index] = tokenizer.mask_token_id

    if device is not None:
        masked = masked.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        model = model.to(device)

    with torch.no_grad():
        outputs = model(input_ids=masked, attention_mask=attention_mask)
        logits = outputs.logits[0, token_index, :]
        log_probs = torch.log_softmax(logits, dim=-1)

    wt_id = _aa_token_id(tokenizer, mutation.wt_aa)
    mut_id = _aa_token_id(tokenizer, mutation.mut_aa)

    return float((log_probs[mut_id] - log_probs[wt_id]).item())


def read_dms_rows(path: str) -> Iterable[Dict[str, str]]:
    sep = "\t" if path.lower().endswith(".tsv") else ","
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for row in reader:
            yield row


def score_dms_table(
    model,
    tokenizer,
    dms_file: str,
    output_file: str,
    column_map: Dict[str, str],
    coordinate_system: str = "spike_1based",
    rbd_start_1based: int = 319,
    single_mutation_only: bool = True,
    device: Optional[str] = None,
    top_k_for_enrichment: int = 100,
) -> Dict[str, float]:
    if not os.path.exists(dms_file):
        raise FileNotFoundError(f"DMS file not found: {dms_file}")

    out_rows = []
    y_true = []
    y_pred = []
    y_true_by_assay: Dict[str, List[float]] = {}
    y_pred_by_assay: Dict[str, List[float]] = {}

    mut_col = column_map.get("mutation", "mutation")
    pos_col = column_map.get("position", "position")
    wt_aa_col = column_map.get("wt_aa", "wt_aa")
    mut_aa_col = column_map.get("mut_aa", "mut_aa")
    wt_seq_col = column_map.get("wt_sequence", "wt_sequence")
    mut_seq_col = column_map.get("mutant_sequence", "mutant_sequence")
    score_col = column_map.get("score", "score")
    assay_col = column_map.get("assay_name", "assay_name")

    for row in read_dms_rows(dms_file):
        mutation_spec = None
        mutation_text = (row.get(mut_col) or "").strip()

        if mutation_text:
            mutation_spec = parse_single_mutation_text(mutation_text)

        if mutation_spec is None and row.get(pos_col) and row.get(wt_aa_col) and row.get(mut_aa_col):
            try:
                mutation_spec = MutationSpec(
                    wt_aa=str(row[wt_aa_col]).strip().upper(),
                    position_1based=int(row[pos_col]),
                    mut_aa=str(row[mut_aa_col]).strip().upper(),
                )
            except Exception:
                mutation_spec = None

        wt_seq = (row.get(wt_seq_col) or "").strip().upper()
        mutant_seq = (row.get(mut_seq_col) or "").strip().upper()

        if mutation_spec is None and wt_seq and mutant_seq:
            mutation_spec = infer_single_mutation_from_sequences(wt_seq, mutant_seq)

        status = "ok"
        pllr = math.nan
        model_score = math.nan

        if mutation_spec is None:
            status = "skip_unparsed_mutation"
        else:
            if single_mutation_only and (row.get(mut_col) and "," in row.get(mut_col, "")):
                status = "skip_multi_mutation"
            else:
                try:
                    # Choose WT context sequence.
                    context_seq = wt_seq if wt_seq else mutant_seq
                    if not context_seq:
                        status = "skip_no_sequence"
                    else:
                        local_pos = to_rbd_local_position(
                            mutation_spec.position_1based,
                            coordinate_system=coordinate_system,
                            rbd_start_1based=rbd_start_1based,
                        )
                        local_mut = MutationSpec(
                            wt_aa=mutation_spec.wt_aa,
                            position_1based=local_pos,
                            mut_aa=mutation_spec.mut_aa,
                        )
                        pllr = score_single_mutation_pllr(
                            model=model,
                            tokenizer=tokenizer,
                            sequence=context_seq,
                            mutation=local_mut,
                            device=device,
                        )
                        model_score = pllr
                except Exception as exc:
                    status = f"error:{type(exc).__name__}:{exc}"

        label_val = row.get(score_col)
        label_float = math.nan
        try:
            if label_val is not None and str(label_val).strip() != "":
                label_float = float(label_val)
        except Exception:
            label_float = math.nan

        if not math.isnan(label_float) and not math.isnan(model_score):
            y_true.append(label_float)
            y_pred.append(model_score)
            assay_name = (row.get(assay_col) or "").strip()
            if assay_name:
                y_true_by_assay.setdefault(assay_name, []).append(label_float)
                y_pred_by_assay.setdefault(assay_name, []).append(model_score)

        out_rows.append(
            {
                "assay_name": row.get(assay_col, ""),
                "mutation": row.get(mut_col, ""),
                "position": row.get(pos_col, ""),
                "wt_aa": row.get(wt_aa_col, ""),
                "mut_aa": row.get(mut_aa_col, ""),
                "label": row.get(score_col, ""),
                "model_score": model_score,
                "pllr": pllr,
                "status": status,
            }
        )

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else ["status"], delimiter="\t")
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

    metrics = summarize_regression_metrics(y_true, y_pred, top_k=top_k_for_enrichment) if y_true else {}
    metrics["n_scored"] = float(len(y_true))
    metrics["n_total"] = float(len(out_rows))
    per_assay = {}
    for assay, y_t in y_true_by_assay.items():
        y_p = y_pred_by_assay.get(assay, [])
        if not y_t:
            continue
        assay_metrics = summarize_regression_metrics(y_t, y_p, top_k=top_k_for_enrichment)
        assay_metrics["n_scored"] = float(len(y_t))
        per_assay[assay] = assay_metrics
    metrics["per_assay"] = per_assay
    return metrics
