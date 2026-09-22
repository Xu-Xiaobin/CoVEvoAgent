#!/usr/bin/env python
"""Compare raw ESM, DAPT zero-shot, and DAPT+DMS SFT on identical DMS splits."""

import argparse
import gc
import logging
import os
import sys
from typing import Dict, List, Tuple

import torch


from covevoagent.models.dms_scoring import score_dms_table  # noqa: E402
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
from covevoagent.models.train_utils import (  # noqa: E402
    deep_update,
    ensure_dir,

    parse_kv_overrides,
    save_json,
    setup_logging,
)
from covevoagent.config_loader import load_config

LOGGER = logging.getLogger("compare_dms_stages")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate raw ESM PLLR, DAPT-adapter PLLR, and DAPT+DMS-SFT "
            "regression on identical DMS valid/test files."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--dapt_adapter_path", required=True)
    parser.add_argument("--sft_model_dir", required=True)
    parser.add_argument(
        "--eval_file",
        action="append",
        required=True,
        help="Repeatable split=/absolute/path.tsv, for example valid=... and test=...",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default=None, help="Default: cuda when available, otherwise cpu.")
    return parser.parse_args()


def parse_eval_files(items: List[str]) -> Dict[str, str]:
    result = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --eval_file value: {item}; expected split=/path/file.tsv")
        split, path = item.split("=", 1)
        split, path = split.strip(), path.strip()
        if not split or not os.path.isfile(path):
            raise FileNotFoundError(f"Invalid evaluation file for split={split!r}: {path}")
        result[split] = path
    return result


def label_stats_from_info(assay_info: Dict) -> Dict[str, LabelStats]:
    return {
        assay: LabelStats(
            mean=float(stats["mean"]),
            std=float(stats["std"]),
            count=int(stats["count"]),
        )
        for assay, stats in assay_info["label_stats"].items()
    }


def release_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return None


def flatten_metrics(
    rows: List[Dict],
    stage: str,
    split: str,
    score_type: str,
    metrics: Dict,
    per_assay_key: str,
):
    overall = metrics.get("overall", metrics)
    rows.append(
        {
            "stage": stage,
            "split": split,
            "score_type": score_type,
            "assay_name": "ALL",
            "n": overall.get("n_samples", overall.get("n_scored")),
            "spearman": overall.get("spearman"),
            "pearson": overall.get("pearson"),
            "top_k_enrichment": overall.get("top_k_enrichment"),
            "ndcg": overall.get("ndcg"),
            "mae": overall.get("mae"),
            "mse": overall.get("mse"),
        }
    )
    for assay, assay_metrics in metrics.get(per_assay_key, {}).items():
        rows.append(
            {
                "stage": stage,
                "split": split,
                "score_type": score_type,
                "assay_name": assay,
                "n": assay_metrics.get("n_samples", assay_metrics.get("n_scored")),
                "spearman": assay_metrics.get("spearman"),
                "pearson": assay_metrics.get("pearson"),
                "top_k_enrichment": assay_metrics.get("top_k_enrichment"),
                "ndcg": assay_metrics.get("ndcg"),
                "mae": assay_metrics.get("mae"),
                "mse": assay_metrics.get("mse"),
            }
        )


def write_summary_tsv(rows: List[Dict], path: str):
    import csv

    fields = [
        "stage",
        "split",
        "score_type",
        "assay_name",
        "n",
        "spearman",
        "pearson",
        "top_k_enrichment",
        "ndcg",
        "mae",
        "mse",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    cfg = deep_update(load_config(args.config), parse_kv_overrides(args.override))
    eval_files = parse_eval_files(args.eval_file)
    ensure_dir(args.output_dir)
    setup_logging(args.output_dir, "compare_dms_stages.log")

    model_name = cfg.get("model", {}).get(
        "model_name_or_path", "facebook/esm2_t33_650M_UR50D"
    )
    dms_cfg = cfg.get("dms", {})
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(model_name)
    column_map = {
        "wt_sequence": dms_cfg.get("wt_sequence_column", "wt_sequence"),
        "mutant_sequence": dms_cfg.get("mutant_sequence_column", "mutant_sequence"),
        "mutation": dms_cfg.get("mutation_column", "mutation"),
        "position": dms_cfg.get("position_column", "position"),
        "wt_aa": dms_cfg.get("wt_aa_column", "wt_aa"),
        "mut_aa": dms_cfg.get("mut_aa_column", "mut_aa"),
        "score": dms_cfg.get("score_column", "score"),
        "assay_name": dms_cfg.get("assay_name_column", "assay_name"),
    }

    output = {
        "model_name_or_path": model_name,
        "dapt_adapter_path": args.dapt_adapter_path,
        "sft_model_dir": args.sft_model_dir,
        "eval_files": eval_files,
        "interpretation": {
            "raw_esm": "zero_shot_pllr",
            "dapt_adapter": "zero_shot_pllr",
            "dapt_dms_sft": "supervised_assay_specific_regression",
            "warning": (
                "Compare rank/correlation metrics across stages. Raw/DAPT PLLR and "
                "SFT regression predictions have different score definitions and "
                "their absolute values are not directly comparable."
            ),
        },
        "results": {},
    }
    summary_rows: List[Dict] = []

    # Zero-shot models are loaded and released sequentially to keep GPU memory bounded.
    for stage, adapter_path in (
        ("raw_esm", None),
        ("dapt_adapter", args.dapt_adapter_path),
    ):
        LOGGER.info("Loading zero-shot stage=%s", stage)
        model = load_mlm_model(model_name)
        if adapter_path:
            model = maybe_load_adapter(model, adapter_path, is_trainable=False)
        stage_result = {}
        for split, eval_file in eval_files.items():
            score_path = os.path.join(args.output_dir, f"{stage}_{split}_pllr.tsv")
            metrics = score_dms_table(
                model=model,
                tokenizer=tokenizer,
                dms_file=eval_file,
                output_file=score_path,
                column_map=column_map,
                coordinate_system=dms_cfg.get("coordinate_system", "spike_1based"),
                rbd_start_1based=int(cfg.get("data", {}).get("rbd_start_1based", 319)),
                single_mutation_only=bool(dms_cfg.get("single_mutation_only", True)),
                device=device,
            )
            stage_result[split] = {"metrics": metrics, "predictions_tsv": score_path}
            flatten_metrics(
                summary_rows, stage, split, "zero_shot_pllr", metrics, "per_assay"
            )
        output["results"][stage] = stage_result
        model = release_model(model)

    # Load the supervised head and the SFT adapter selected by early stopping.
    artifacts = load_dms_sft_head_artifacts(args.sft_model_dir)
    assay_info = artifacts["assay_info"]
    head_state = artifacts["head_state"]
    assay_to_id = {str(k): int(v) for k, v in assay_info["assay_to_id"].items()}
    label_stats = label_stats_from_info(assay_info)

    sft_adapter = os.path.join(args.sft_model_dir, "best_adapter")
    if not os.path.isdir(sft_adapter):
        raise FileNotFoundError(f"SFT best_adapter not found: {sft_adapter}")
    backbone = maybe_load_adapter(
        load_mlm_model(model_name), sft_adapter, is_trainable=False
    )
    sft_model = DmsMultiAssayRegressor(
        backbone_model=backbone,
        num_assays=int(head_state["num_assays"]),
        hidden_size=int(head_state["hidden_size"]),
        head_dropout=float(dms_cfg.get("head_dropout", 0.1)),
        loss_type=str(head_state.get("loss_type", dms_cfg.get("loss_type", "mse"))),
        pooling=str(head_state.get("pooling", dms_cfg.get("pooling", "cls"))),
    )
    sft_model.assay_heads.load_state_dict(head_state["assay_head_state_dict"])

    sft_result = {}
    for split, eval_file in eval_files.items():
        dataset, dataset_summary = build_dms_eval_dataset(
            cfg=cfg,
            tokenizer=tokenizer,
            eval_file=eval_file,
            split_name=split,
            assay_to_id=assay_to_id,
            label_stats=label_stats,
            max_length=None,
        )
        evaluated = evaluate_dms_dataset(
            model=sft_model,
            dataset=dataset,
            tokenizer=tokenizer,
            assay_to_id=assay_to_id,
            label_stats=label_stats,
            normalize_labels_by_assay=bool(
                assay_info.get("normalize_labels_by_assay", True)
            ),
            batch_size=int(cfg.get("training", {}).get("per_device_eval_batch_size", 8)),
            device=device,
        )
        prediction_path = os.path.join(
            args.output_dir, f"dapt_dms_sft_{split}_predictions.tsv"
        )
        save_prediction_rows(evaluated["prediction_rows"], prediction_path)
        metrics = {
            "overall": evaluated["overall"],
            "by_assay": evaluated["by_assay"],
            "by_phenotype": evaluated["by_phenotype"],
            "by_target": evaluated["by_target"],
        }
        sft_result[split] = {
            "metrics": metrics,
            "dataset_summary": dataset_summary,
            "predictions_tsv": prediction_path,
        }
        flatten_metrics(
            summary_rows,
            "dapt_dms_sft",
            split,
            "supervised_regression",
            metrics,
            "by_assay",
        )
    output["results"]["dapt_dms_sft"] = sft_result

    summary_path = os.path.join(args.output_dir, "compare_dms_stages_summary.tsv")
    report_path = os.path.join(args.output_dir, "compare_dms_stages.json")
    write_summary_tsv(summary_rows, summary_path)
    output["summary_tsv"] = summary_path
    save_json(output, report_path)
    LOGGER.info("Comparison complete: %s", report_path)


if __name__ == "__main__":
    main()
