#!/usr/bin/env python
import argparse
import csv
import json
import logging
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


from covevoagent.models import dms_sft as base  # noqa: E402
from covevoagent.models.covevo_escape import CoVEvoEscapeEncoder, CoVEvoEscapeCollator, CoVEvoEscapeDataset  # noqa: E402
from covevoagent.models.metrics import summarize_regression_metrics  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir, resolve_head_path, HEAD_COVEVO_ESCAPE,
)
from covevoagent.models.train_utils import deep_update, parse_kv_overrides, save_json, set_global_seed  # noqa: E402
from covevoagent.config_loader import load_config


LOGGER = logging.getLogger("eval_dms_sft_v3")


def parse_args():
    parser = argparse.ArgumentParser(description="Independent evaluator for v3 paired DMS SFT models.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--splits", default=None,
                        help="comma-separated subset of train,valid,test (default: all)")
    return parser.parse_args()


def setup_logging(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "eval_dms_sft_v3.log"
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return log_path


def inverse_transform(pred_norm, assay_ids, id_to_assay, label_stats):
    pred_raw = []
    for pred, assay_id in zip(pred_norm, assay_ids):
        assay = id_to_assay[int(assay_id)]
        stats = label_stats[assay]
        pred_raw.append(float(pred) * float(stats.std) + float(stats.mean))
    return pred_raw


def add_error_metrics(metrics, y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    metrics = dict(metrics)
    metrics["n_samples"] = float(len(yt))
    metrics["mae"] = float(np.mean(np.abs(yp - yt))) if len(yt) else float("nan")
    metrics["mse"] = float(np.mean((yp - yt) ** 2)) if len(yt) else float("nan")
    return metrics


def grouped_metrics(rows, preds, key_fn):
    y_true_by_key = defaultdict(list)
    y_pred_by_key = defaultdict(list)
    for row, pred in zip(rows, preds):
        key = key_fn(row)
        y_true_by_key[key].append(float(row["score_raw"]))
        y_pred_by_key[key].append(float(pred))

    out = {}
    for key in sorted(y_true_by_key):
        y_true = y_true_by_key[key]
        y_pred = y_pred_by_key[key]
        metrics = summarize_regression_metrics(y_true, y_pred) if y_true else {}
        out[key] = add_error_metrics(metrics, y_true, y_pred)
    return out


def write_predictions(rows, preds, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant_id",
        "target",
        "assay_name",
        "phenotype",
        "mutation",
        "position",
        "score_true",
        "score_pred",
        "score_error",
        "score_abs_error",
        "antibody_name",
        "serum_or_donor_id",
        "source_study",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row, pred in zip(rows, preds):
            y = float(row["score_raw"])
            p = float(pred)
            writer.writerow(
                {
                    "variant_id": row.get("variant_id", ""),
                    "target": row.get("target", ""),
                    "assay_name": row.get("assay_name", ""),
                    "phenotype": row.get("phenotype", ""),
                    "mutation": row.get("mutation", ""),
                    "position": row.get("position", ""),
                    "score_true": y,
                    "score_pred": p,
                    "score_error": p - y,
                    "score_abs_error": abs(p - y),
                    "antibody_name": row.get("antibody_name", ""),
                    "serum_or_donor_id": row.get("serum_or_donor_id", ""),
                    "source_study": row.get("source_study", ""),
                }
            )


def write_flat_metrics(metrics_by_split, path: Path):
    rows = []
    for split, payload in metrics_by_split.items():
        for group_type, group_payload in (
            ("overall", {"overall": payload["metrics"]["overall"]}),
            ("by_assay", payload["metrics"]["by_assay"]),
            ("by_target", payload["metrics"]["by_target"]),
            ("by_assay_target", payload["metrics"]["by_assay_target"]),
        ):
            for group, metrics in group_payload.items():
                row = {"split": split, "group_type": group_type, "group": group}
                row.update(metrics)
                rows.append(row)

    fields = [
        "split",
        "group_type",
        "group",
        "n_samples",
        "spearman",
        "pearson",
        "mae",
        "mse",
        "top_k_enrichment",
        "ndcg",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_rows_and_datasets(cfg, tokenizer, head_bundle):
    raw = base._read_split_files_or_single_table(cfg)
    epitope_tsv = cfg.get("v3", {}).get("epitope_tsv")
    if epitope_tsv:
        _edist = {}
        with open(epitope_tsv) as _fh:
            next(_fh)
            for _line in _fh:
                _sp, _, _d = _line.split("\t")
                _edist[int(_sp)] = float(_d)
        for _s, _rows in raw.items():
            for _r in _rows:
                try:
                    _r["epitope_distance"] = _edist.get(int(float(_r["position"])), "")
                except (TypeError, ValueError):
                    _r["epitope_distance"] = ""

    rows = {}
    for split, split_rows in raw.items():
        rows[split] = base._prepare_rows_for_split(split_rows, split, cfg)[0]

    assays = base.build_assay_vocab(rows["train"])
    if list(assays.keys()) != list(head_bundle["assays"].keys()):
        LOGGER.warning("Assay vocab differs from head bundle. recomputed=%s head=%s", assays, head_bundle["assays"])
    label_stats = base.compute_label_stats(rows["train"], assays)
    rows, _ = base.attach_assay_ids_and_labels(rows, assays, label_stats, True)

    targets = {x: i for i, x in enumerate(sorted({r["target"] for r in rows["train"]}))}
    if targets != head_bundle["targets"]:
        LOGGER.warning("Target vocab differs from head bundle. recomputed=%s head=%s", targets, head_bundle["targets"])

    source_maps = {
        split: {(x.get("variant_id"), x.get("assay_name")): x for x in split_rows}
        for split, split_rows in raw.items()
    }
    thresholds = {
        tuple(k.split("|", 1)): float(v)
        for k, v in head_bundle.get("thresholds", {}).items()
        if "|" in k
    }
    cols = list(head_bundle["feature_columns"])
    fstats = head_bundle["feature_stats"]
    rbd_start = int(cfg["data"]["rbd_start_1based"])
    max_length = int(cfg["dms"]["max_length"])

    for split in rows:
        source_map = source_maps[split]
        for row in rows[split]:
            source = source_map[(row["variant_id"], row["assay_name"])]
            row["wt_sequence"] = base.normalize_sequence(source[cfg["dms"]["wt_sequence_column"]])
            row["local_position_0based"] = int(row["position"]) - rbd_start
            row["target_id"] = targets[row["target"]]
            threshold = thresholds.get((row["assay_name"], row["target"]), float("inf"))
            row["top_label"] = float(float(row["score_raw"]) >= threshold)
            for col in cols:
                row[col] = source.get(col, "")

    ab_seq = None
    ab_fasta = cfg.get("dms", {}).get("ab_fasta")
    if ab_fasta:
        seqs = [ln.strip() for ln in open(ab_fasta) if ln.strip() and not ln.startswith(">")]
        ab_seq = "".join(seqs)
    datasets = {
        split: CoVEvoEscapeDataset(split_rows, tokenizer, max_length, cols, fstats, ab_sequence=ab_seq)
        for split, split_rows in rows.items()
    }
    return rows, datasets, assays, label_stats, targets, cols, fstats


def evaluate_split(model, dataset, rows, tokenizer, assay_to_id, label_stats, batch_size, device):
    collator = CoVEvoEscapeCollator(tokenizer)
    id_to_assay = [None] * len(assay_to_id)
    for assay, idx in assay_to_id.items():
        id_to_assay[int(idx)] = assay

    pred_norm = []
    assay_ids = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            batch = collator([dataset[i] for i in range(start, end)])
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(
                wt_input_ids=batch["wt_input_ids"],
                mut_input_ids=batch["mut_input_ids"],
                wt_attention_mask=batch["wt_attention_mask"],
                mut_attention_mask=batch["mut_attention_mask"],
                mutation_token_idx=batch["mutation_token_idx"],
                external_features=batch["external_features"],
                assay_id=batch["assay_id"],
                target_id=batch["target_id"],
                labels=None,
                top_label=None,
            )
            pred_norm.extend(outputs["logits"].detach().cpu().tolist())
            assay_ids.extend(batch["assay_id"].detach().cpu().tolist())

    pred_raw = inverse_transform(pred_norm, assay_ids, id_to_assay, label_stats)
    y_true = [float(row["score_raw"]) for row in rows]
    overall = add_error_metrics(summarize_regression_metrics(y_true, pred_raw), y_true, pred_raw)
    by_assay = grouped_metrics(rows, pred_raw, lambda r: r["assay_name"])
    by_target = grouped_metrics(rows, pred_raw, lambda r: r["target"])
    by_assay_target = grouped_metrics(rows, pred_raw, lambda r: f"{r['assay_name']}|{r['target']}")
    return pred_raw, {
        "overall": overall,
        "by_assay": by_assay,
        "by_target": by_target,
        "by_assay_target": by_assay_target,
    }


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    log_path = setup_logging(output_dir)
    LOGGER.info("Log file: %s", log_path)

    cfg = deep_update(load_config(args.config), parse_kv_overrides(args.override))
    set_global_seed(int(cfg["experiment"].get("seed", 42)))
    model_dir = Path(args.model_dir)
    head_path = resolve_head_path(model_dir, HEAD_COVEVO_ESCAPE)
    adapter_path = resolve_adapter_dir(model_dir)
    head_bundle = torch.load(head_path, map_location="cpu", weights_only=False)

    device_text = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_text)
    batch_size = args.batch_size or int(cfg.get("training", {}).get("per_device_eval_batch_size", 16))
    LOGGER.info("Using device=%s batch_size=%s", device, batch_size)

    tokenizer = load_tokenizer(cfg["model"]["model_name_or_path"])
    rows, datasets, assays, label_stats, targets, cols, fstats = build_rows_and_datasets(cfg, tokenizer, head_bundle)
    LOGGER.info("Built datasets: %s", {k: len(v) for k, v in datasets.items()})

    backbone = maybe_load_adapter(
        load_mlm_model(cfg["model"]["model_name_or_path"]),
        str(adapter_path),
        is_trainable=False,
    )
    model = CoVEvoEscapeEncoder(backbone, len(assays), len(targets), len(cols) * 2, cfg["covevo"])
    model.heads.load_state_dict(head_bundle["heads"])
    model.assay_embedding.load_state_dict(head_bundle["assay_embedding"])
    model.target_embedding.load_state_dict(head_bundle["target_embedding"])
    model.to(device)

    results = {}
    splits = (args.splits.split(",") if args.splits else ["train", "valid", "test"])
    for split in splits:
        if split not in datasets:
            continue
        LOGGER.info("Evaluating split=%s rows=%s", split, len(datasets[split]))
        preds, metrics = evaluate_split(
            model=model,
            dataset=datasets[split],
            rows=rows[split],
            tokenizer=tokenizer,
            assay_to_id=assays,
            label_stats=label_stats,
            batch_size=batch_size,
            device=device,
        )
        pred_path = output_dir / f"dms_sft_v3_predictions_{split}.tsv"
        write_predictions(rows[split], preds, pred_path)
        results[split] = {
            "eval_file": cfg["dms"][f"{split}_file"],
            "n_rows": len(rows[split]),
            "metrics": metrics,
            "predictions_tsv": str(pred_path),
        }
        LOGGER.info("Split=%s overall=%s", split, metrics["overall"])

    metrics_path = output_dir / "eval_dms_sft_v3.json"
    flat_path = output_dir / "dms_sft_v3_metrics_by_group.tsv"
    output = {
        "model_dir": str(model_dir),
        "head_path": str(head_path),
        "adapter_path": str(adapter_path),
        "config": cfg,
        "batch_size": batch_size,
        "device": str(device),
        "assays": assays,
        "targets": targets,
        "label_stats": {
            assay: {"mean": float(stats.mean), "std": float(stats.std), "count": int(stats.count)}
            for assay, stats in label_stats.items()
        },
        "feature_columns": cols,
        "feature_stats": fstats,
        "results": results,
    }
    save_json(json_safe(output), str(metrics_path))
    write_flat_metrics(results, flat_path)
    LOGGER.info("Saved metrics: %s", metrics_path)
    LOGGER.info("Saved flat metrics: %s", flat_path)


if __name__ == "__main__":
    main()
