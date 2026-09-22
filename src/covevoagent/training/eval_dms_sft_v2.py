#!/usr/bin/env python
import argparse
import logging
import os
import sys
from typing import Dict

import torch


from covevoagent.models.dms_sft import (  # noqa: E402
    DmsMultiAssayRegressor,
    LabelStats,
    build_dms_eval_dataset,
    evaluate_dms_dataset,
    load_dms_sft_head_artifacts,
    save_prediction_rows,
)
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir,
)
from covevoagent.models.train_utils import deep_update, ensure_dir, parse_kv_overrides, save_json, setup_logging  # noqa: E402
from covevoagent.config_loader import load_config
from covevoagent import paths


LOGGER = logging.getLogger("eval_dms_sft")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DMS supervised finetuning model.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--model_dir", type=str, default=None, help="Training output dir that contains dms_sft_head.pt")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument(
        "--eval_file",
        action="append",
        default=None,
        help="Format: split_name=/abs/path/file.tsv . Repeatable.",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--output_json", type=str, default=None)
    return parser.parse_args()


def parse_eval_files(items, cfg: dict) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --eval_file format: {item}. Expected split_name=/abs/path/file.tsv")
        split_name, path = item.split("=", 1)
        out[split_name.strip()] = path.strip()

    if out:
        return out

    dms_cfg = cfg.get("dms", {})
    if dms_cfg.get("valid_file"):
        out["valid"] = str(dms_cfg["valid_file"])
    if dms_cfg.get("test_file"):
        out["test"] = str(dms_cfg["test_file"])
    if out:
        return out

    raise ValueError(
        "No eval files provided. Use --eval_file split=path or set dms.valid_file / dms.test_file in config."
    )


def _label_stats_from_assay_info(assay_info: Dict) -> Dict[str, LabelStats]:
    return {
        assay: LabelStats(
            mean=float(stats["mean"]),
            std=float(stats["std"]),
            count=int(stats["count"]),
        )
        for assay, stats in assay_info.get("label_stats", {}).items()
    }


def _resolve_backbone_and_adapter_paths(model_dir: str, cfg: dict, explicit_adapter_path: str | None):
    model_cfg = cfg.get("model", {})
    base_model_name = model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D")

    best_backbone_dir = os.path.join(model_dir, "best_backbone")
    best_adapter_dir = os.path.join(model_dir, "best_adapter")
    if os.path.isdir(best_backbone_dir):
        return best_backbone_dir, None
    if explicit_adapter_path:
        return base_model_name, explicit_adapter_path
    if os.path.isdir(best_adapter_dir):
        return base_model_name, best_adapter_dir
    return base_model_name, None


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = deep_update(cfg, parse_kv_overrides(args.override))

    model_dir = args.model_dir or cfg.get("experiment", {}).get("output_dir", str(paths.output_dir()))
    output_dir = args.output_dir or os.path.join(model_dir, "eval_dms_sft")
    ensure_dir(output_dir)
    log_path = setup_logging(output_dir=output_dir, log_name="eval_dms_sft.log")
    LOGGER.info("Log file: %s", log_path)

    eval_files = parse_eval_files(args.eval_file, cfg)
    artifact_bundle = load_dms_sft_head_artifacts(model_dir)
    assay_info = artifact_bundle["assay_info"]
    head_state = artifact_bundle["head_state"]
    assay_to_id = {str(k): int(v) for k, v in assay_info["assay_to_id"].items()}
    label_stats = _label_stats_from_assay_info(assay_info)
    normalize_labels_by_assay = bool(assay_info.get("normalize_labels_by_assay", True))

    backbone_load_path, adapter_path = _resolve_backbone_and_adapter_paths(model_dir, cfg, args.adapter_path)
    tokenizer = load_tokenizer(cfg.get("model", {}).get("model_name_or_path", backbone_load_path))
    backbone_model = load_mlm_model(backbone_load_path)
    if adapter_path:
        backbone_model = maybe_load_adapter(backbone_model, adapter_path, is_trainable=False)

    model = DmsMultiAssayRegressor(
        backbone_model=backbone_model,
        num_assays=int(head_state["num_assays"]),
        hidden_size=int(head_state["hidden_size"]),
        head_dropout=float(cfg.get("dms", {}).get("head_dropout", 0.1)),
        loss_type=str(head_state.get("loss_type", cfg.get("dms", {}).get("loss_type", "mse"))),
        pooling=str(head_state.get("pooling", cfg.get("dms", {}).get("pooling", "cls"))),
    )
    model.assay_heads.load_state_dict(head_state["assay_head_state_dict"])

    results = {}
    for split_name, eval_path in eval_files.items():
        dataset, dataset_summary = build_dms_eval_dataset(
            cfg=cfg,
            tokenizer=tokenizer,
            eval_file=eval_path,
            split_name=split_name,
            assay_to_id=assay_to_id,
            label_stats=label_stats,
            max_length=None,
        )
        eval_result = evaluate_dms_dataset(
            model=model,
            dataset=dataset,
            tokenizer=tokenizer,
            assay_to_id=assay_to_id,
            label_stats=label_stats,
            normalize_labels_by_assay=normalize_labels_by_assay,
            batch_size=int(cfg.get("training", {}).get("per_device_eval_batch_size", 8)),
            device="cuda" if torch.cuda.is_available() else None,
        )
        pred_path = os.path.join(output_dir, f"dms_sft_predictions_{split_name}.tsv")
        save_prediction_rows(eval_result["prediction_rows"], pred_path)
        results[split_name] = {
            "eval_file": eval_path,
            "dataset_summary": dataset_summary,
            "metrics": {
                "overall": eval_result["overall"],
                "by_assay": eval_result["by_assay"],
                "by_phenotype": eval_result["by_phenotype"],
            },
            "predictions_tsv": pred_path,
        }

    output = {
        "model_dir": model_dir,
        "backbone_load_path": backbone_load_path,
        "adapter_path": adapter_path,
        "assay_vocab_path": artifact_bundle["assay_vocab_path"],
        "head_path": artifact_bundle["head_path"],
        "eval_files": eval_files,
        "results": results,
    }
    output_json = args.output_json or os.path.join(output_dir, "eval_dms_sft.json")
    save_json(output, output_json)
    LOGGER.info("Saved DMS SFT evaluation report: %s", output_json)


if __name__ == "__main__":
    main()
