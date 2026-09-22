#!/usr/bin/env python
"""G21 fairness extension (Design B) — v3 evaluated in E2VD's dimension.

Collects the v3 `classification_logits` (sigmoid probabilities) and reports
E2VD's official binary metrics, grouped overall / by_assay / by_target /
by_assay_target: AUC, accuracy, precision, recall, F1, binarized-Pearson,
top-10% positive enrichment. Truth labels come from the head bundle's saved
binarization thresholds (absolute E2VD cutoffs from the classification config).

Modes:
  single model : --model_dir <out> --output_dir <eval> --splits valid,test
  checkpoint sweep : add --checkpoints checkpoint-100 ... — evaluates each
    checkpoint on valid+test; headline = best valid overall AUC.

Usage:
  python scripts/eval_dms_sft_v3_classification.py \
      --config configs/train_dms_sft_v3_classification.yaml \
      --model_dir output/dms_sft/dms_sft_v3_classification \
      --output_dir output/dms_sft/dms_sft_v3_classification/eval_cls \
      --splits valid,test --checkpoints checkpoint-100 checkpoint-200
"""
import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


from covevoagent.training import eval_dms_sft_v3 as ev  # noqa: E402
from covevoagent.models.dms_sft_v3 import MutationEffectEncoder, PairedDmsCollator  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir, resolve_head_path, HEAD_V3,
)
from covevoagent.models.train_utils import deep_update, parse_kv_overrides, set_global_seed  # noqa: E402
from covevoagent.config_loader import load_config

LOGGER = logging.getLogger("eval_dms_sft_v3_classification")


def parse_args():
    p = argparse.ArgumentParser(description="Classification evaluator for v3 (G21 alignment, Design B).")
    p.add_argument("--config", required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--override", nargs="*", default=None)
    p.add_argument("--splits", default="valid,test")
    p.add_argument("--checkpoints", nargs="*", default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--device", default=None)
    return p.parse_args()


def binary_metrics(y_true_bin, y_prob):
    yt = np.asarray(y_true_bin, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    n = len(yt)
    pos = int(yt.sum())
    out = {"n_samples": float(n), "pos_rate": float(pos / n) if n else float("nan")}
    if n < 2:
        return out
    if 0 < pos < n:
        out["auc"] = float(roc_auc_score(yt, yp))
    pred = (yp >= 0.5).astype(int)
    out["accuracy"] = float(accuracy_score(yt, pred))
    if pred.sum() > 0:
        out["precision"] = float(precision_score(yt, pred))
        out["recall"] = float(recall_score(yt, pred))
        out["f1"] = float(f1_score(yt, pred))
    k = max(1, int(0.1 * n))
    top = np.argsort(-yp)[:k]
    out["pos_top10_enrichment"] = float((yt[top].sum() / k) / (pos / n)) if pos > 0 else float("nan")
    out["binarized_pearson"] = float(np.corrcoef(yt, yp)[0, 1]) if n > 1 else float("nan")
    return out


def grouped_binary(rows, probs, key_fn):
    by_key = defaultdict(lambda: ([], []))
    for row, p in zip(rows, probs):
        yt, yp = by_key[key_fn(row)]
        yt.append(float(row["top_label"]))
        yp.append(float(p))
    return {k: binary_metrics(yt, yp) for k, (yt, yp) in sorted(by_key.items())}


def evaluate_split_cls(model, dataset, rows, tokenizer, batch_size, device):
    collator = PairedDmsCollator(tokenizer)
    probs = []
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
            probs.extend(torch.sigmoid(outputs["classification_logits"]).detach().cpu().tolist())
    metrics = {
        "overall": binary_metrics([float(r["top_label"]) for r in rows], probs),
        "by_assay": grouped_binary(rows, probs, lambda r: r["assay_name"]),
        "by_target": grouped_binary(rows, probs, lambda r: r["target"]),
        "by_assay_target": grouped_binary(rows, probs, lambda r: f"{r['assay_name']}|{r['target']}"),
    }
    return probs, metrics


def write_predictions(rows, probs, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("variant_id\ttarget\tassay_name\tmutation\tposition\tscore_raw\ttop_label\tprob\n")
        for row, p in zip(rows, probs):
            f.write(f"{row['variant_id']}\t{row['target']}\t{row['assay_name']}\t{row['mutation']}\t"
                    f"{row['position']}\t{row['score_raw']}\t{row['top_label']}\t{p:.6f}\n")


def build_model_for_bundle(cfg, bundle, backbone_path, device):
    backbone = maybe_load_adapter(load_mlm_model(cfg["model"]["model_name_or_path"]),
                                  str(backbone_path), is_trainable=False)
    model = MutationEffectEncoder(backbone, len(bundle["assays"]), len(bundle["targets"]),
                                  len(bundle["feature_columns"]) * 2, cfg["v3"])
    model.heads.load_state_dict(bundle["heads"])
    model.assay_embedding.load_state_dict(bundle["assay_embedding"])
    model.target_embedding.load_state_dict(bundle["target_embedding"])
    return model.to(device)


def build_model_for_checkpoint(cfg, bundle, ckpt_dir, device):
    state = torch.load(Path(ckpt_dir) / "pytorch_model.bin", map_location="cpu", weights_only=False)
    ck_bundle = dict(bundle)
    ck_bundle["heads"] = {k[len("heads."):]: v for k, v in state.items() if k.startswith("heads.")}
    ck_bundle["assay_embedding"] = {"weight": state["assay_embedding.weight"]}
    ck_bundle["target_embedding"] = {"weight": state["target_embedding.weight"]}
    adapter_state = {k[len("backbone_model."):]: v for k, v in state.items() if k.startswith("backbone_model.")}

    from peft import LoraConfig, TaskType, get_peft_model
    from covevoagent.models.model import infer_present_suffixes, list_linear_module_names
    backbone = load_mlm_model(cfg["model"]["model_name_or_path"])
    targets_mod = infer_present_suffixes(list_linear_module_names(backbone), ["query", "key", "value", "dense"])
    peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                          task_type=TaskType.FEATURE_EXTRACTION, target_modules=targets_mod)
    backbone = get_peft_model(backbone, peft_cfg)
    backbone.load_state_dict(adapter_state, strict=False)
    model = MutationEffectEncoder(backbone, len(ck_bundle["assays"]), len(ck_bundle["targets"]),
                                  len(ck_bundle["feature_columns"]) * 2, cfg["v3"])
    model.heads.load_state_dict(ck_bundle["heads"])
    model.assay_embedding.load_state_dict(ck_bundle["assay_embedding"])
    model.target_embedding.load_state_dict(ck_bundle["target_embedding"])
    return model.to(device)


def run_splits(model, datasets, rows, tokenizer, batch_size, device, splits, out, tag):
    results = {}
    for split in splits:
        if split not in datasets:
            continue
        probs, metrics = evaluate_split_cls(model, datasets[split], rows[split], tokenizer,
                                            batch_size, device)
        write_predictions(rows[split], probs, out / f"classification_predictions_{split}_{tag}.tsv")
        results[split] = metrics
        LOGGER.info("%s %s overall: %s", tag, split, metrics["overall"])
        LOGGER.info("%s %s by_assay AUC: %s", tag, split,
                    {k: round(v.get("auc", float("nan")), 3) for k, v in metrics["by_assay"].items()})
    return results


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
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
                        handlers=[logging.FileHandler(out / "eval_cls.log"),
                                  logging.StreamHandler(sys.stdout)])
    cfg = deep_update(load_config(args.config), parse_kv_overrides(args.override))
    set_global_seed(int(cfg["experiment"].get("seed", 42)))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    batch_size = args.batch_size or int(cfg.get("training", {}).get("per_device_eval_batch_size", 16))

    model_dir = Path(args.model_dir)
    ref_bundle = torch.load(resolve_head_path(model_dir, HEAD_V3), map_location="cpu", weights_only=False)
    tokenizer = load_tokenizer(cfg["model"]["model_name_or_path"])
    rows, datasets, assays, label_stats, targets, cols, fstats = ev.build_rows_and_datasets(
        cfg, tokenizer, ref_bundle)
    splits = args.splits.split(",")
    LOGGER.info("datasets: %s; splits=%s", {k: len(v) for k, v in datasets.items()}, splits)

    if args.checkpoints:
        comparison = {}
        for ckpt in args.checkpoints:
            ckpt_dir = model_dir / ckpt
            if not (ckpt_dir / "pytorch_model.bin").exists():
                LOGGER.warning("skip %s (no pytorch_model.bin)", ckpt)
                continue
            LOGGER.info("=== checkpoint %s ===", ckpt)
            model = build_model_for_checkpoint(cfg, ref_bundle, ckpt_dir, device)
            comparison[ckpt] = run_splits(model, datasets, rows, tokenizer, batch_size, device,
                                          splits, out, ckpt)
        with open(out / "checkpoint_comparison.json", "w") as fh:
            json.dump(json_safe(comparison), fh, indent=2)
        best = None
        for ckpt, res in comparison.items():
            if "valid" in res and res["valid"]["overall"].get("auc") is not None:
                auc = res["valid"]["overall"]["auc"]
                if best is None or auc > best[1]:
                    best = (ckpt, auc)
        if best:
            LOGGER.info("BEST by valid overall AUC: %s (%.4f)", best[0], best[1])
            with open(out / "best_checkpoint.txt", "w") as fh:
                fh.write(f"{best[0]}\t{best[1]:.6f}\n")
        else:
            LOGGER.warning("no checkpoint had valid AUC (single-class valid groups?)")
    else:
        bundle_backbone = model_dir / "best_adapter"
        model = build_model_for_bundle(cfg, ref_bundle, bundle_backbone, device)
        results = run_splits(model, datasets, rows, tokenizer, batch_size, device, splits, out, "final")
        with open(out / "classification_metrics.json", "w") as fh:
            json.dump(json_safe(results), fh, indent=2)

    LOGGER.info("done -> %s", out)


if __name__ == "__main__":
    main()
