#!/usr/bin/env python
import argparse
import inspect
import logging
import os
import sys
from collections import Counter
from typing import Dict, Optional

import torch


from transformers import Trainer, TrainingArguments

from covevoagent.models.data import (  # noqa: E402
    build_data_collator,
    build_tokenize_fn,
    infer_max_length_from_tsv,
    load_hf_tsv_dataset,
)
from covevoagent.models.metrics import safe_perplexity  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model,
    load_tokenizer,
    maybe_load_adapter,
    tokenizer_special_tokens_summary,
)
from covevoagent.models.train_utils import (  # noqa: E402
    deep_update,

    parse_kv_overrides,
    save_json,
    setup_logging,
)
from covevoagent.config_loader import load_config
from covevoagent import paths


LOGGER = logging.getLogger("eval_mlm")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MLM loss/perplexity on one or multiple splits.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--eval_file", action="append", default=None, help="Format: split_name=/abs/path/file.tsv")
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--eval_by_lineage", action="store_true", help="Compute lineage-stratified MLM metrics.")
    parser.add_argument("--lineage_top_n", type=int, default=20, help="Max number of top lineages per split to evaluate.")
    parser.add_argument("--lineage_min_count", type=int, default=1000, help="Minimum samples to include a lineage.")
    parser.add_argument(
        "--lineage_holdout_list",
        type=str,
        default=None,
        help="Optional text file (one lineage root per line) to evaluate held-out lineage subset.",
    )
    return parser.parse_args()


def parse_eval_files(arg_items, cfg):
    out = {}
    if arg_items:
        for item in arg_items:
            if "=" not in item:
                raise ValueError(f"Invalid --eval_file format: {item}. Expect split=path")
            split, path = item.split("=", 1)
            split = split.strip()
            path = path.strip()
            if not split or not path:
                raise ValueError(f"Invalid --eval_file format: {item}")
            out[split] = path
        return out

    data_cfg = cfg.get("data", {})
    candidates = {
        "time_val": data_cfg.get("prepared_valid_tsv"),
        "test": data_cfg.get("prepared_test_tsv"),
        "random_val": data_cfg.get("prepared_random_val_tsv"),
        "lineage_val": data_cfg.get("prepared_lineage_val_tsv"),
    }
    for split, path in candidates.items():
        if path and os.path.exists(path):
            out[split] = path

    if not out:
        raise ValueError(
            "No eval files found. Provide --eval_file split=path or run prepare_dataset to generate prepared_valid/test tsv."
        )
    return out


def read_lineage_holdout_roots(path: Optional[str]) -> set[str]:
    roots = set()
    if not path:
        return roots
    if not os.path.exists(path):
        raise FileNotFoundError(f"lineage_holdout_list not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            token = line.strip()
            if token and not token.startswith("#"):
                roots.add(token)
    return roots


def lineage_in_roots(lineage: str, roots: set[str]) -> bool:
    if not lineage:
        return False
    for root in roots:
        if lineage == root or lineage.startswith(root + "."):
            return True
    return False


def sanitize_metric_label(s: str) -> str:
    out = []
    for ch in s:
        if ch.isalnum() or ch in {"_", "-", "."}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def evaluate_model_on_files(
    cfg: dict,
    model_name: str,
    eval_files: Dict[str, str],
    adapter_path: Optional[str] = None,
    eval_by_lineage: bool = False,
    lineage_top_n: int = 20,
    lineage_min_count: int = 1000,
    lineage_holdout_list: Optional[str] = None,
) -> Dict:
    exp_cfg = cfg.get("experiment", {})
    model_cfg = cfg.get("model", {})
    tok_cfg = cfg.get("tokenization", {})
    data_cfg = cfg.get("data", {})

    tokenizer = load_tokenizer(model_name)
    model = load_mlm_model(model_name)
    if adapter_path:
        model = maybe_load_adapter(model, adapter_path, is_trainable=False)

    seq_col = str(data_cfg.get("sequence_column", "sequence"))
    max_length_cfg = tok_cfg.get("max_length", "auto")
    if isinstance(max_length_cfg, str) and max_length_cfg.lower() == "auto":
        max_length = infer_max_length_from_tsv(
            data_cfg.get("prepared_train_tsv"),
            sequence_column=seq_col,
            default_value=256,
            cap_value=1024,
        )
    else:
        max_length = int(max_length_cfg)

    tokenized = {}
    raw_datasets = {}
    tok_fn = build_tokenize_fn(
        tokenizer=tokenizer,
        max_length=max_length,
        sequence_column=seq_col,
        truncation=bool(tok_cfg.get("truncation", True)),
    )

    for split, path in eval_files.items():
        raw_ds = load_hf_tsv_dataset(path, split_name=split)
        raw_datasets[split] = raw_ds
        tokenized[split] = raw_ds.map(tok_fn, batched=True, remove_columns=raw_ds.column_names)

    # eval-only trainer (version compatible)
    ta_sig = inspect.signature(TrainingArguments.__init__)
    ta_supported = set(ta_sig.parameters.keys())
    ta_kwargs = {}
    ta_kwargs["output_dir"] = exp_cfg.get("output_dir", str(paths.output_dir()))
    if "do_train" in ta_supported:
        ta_kwargs["do_train"] = False
    if "do_eval" in ta_supported:
        ta_kwargs["do_eval"] = True
    if "per_device_eval_batch_size" in ta_supported:
        ta_kwargs["per_device_eval_batch_size"] = int(cfg.get("training", {}).get("per_device_eval_batch_size", 8))
    if "dataloader_num_workers" in ta_supported:
        ta_kwargs["dataloader_num_workers"] = int(cfg.get("training", {}).get("dataloader_num_workers", 4))
    if "remove_unused_columns" in ta_supported:
        ta_kwargs["remove_unused_columns"] = True
    if "report_to" in ta_supported:
        ta_kwargs["report_to"] = []

    cuda_available = torch.cuda.is_available()
    bf16_requested = bool(model_cfg.get("bf16", True))
    bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)()) if cuda_available else False
    bf16_enabled = bf16_requested and cuda_available and bf16_supported
    if "bf16" in ta_supported:
        ta_kwargs["bf16"] = bf16_enabled
    if "fp16" in ta_supported:
        ta_kwargs["fp16"] = False
    if not cuda_available:
        if "use_cpu" in ta_supported:
            ta_kwargs["use_cpu"] = True
        if "no_cuda" in ta_supported:
            ta_kwargs["no_cuda"] = True

    eval_args = TrainingArguments(**ta_kwargs)

    trainer_sig = inspect.signature(Trainer.__init__)
    trainer_supported = set(trainer_sig.parameters.keys())
    trainer_kwargs = {
        "model": model,
        "args": eval_args,
    }
    if "data_collator" in trainer_supported:
        trainer_kwargs["data_collator"] = build_data_collator(
            tokenizer, mlm_probability=float(tok_cfg.get("mlm_probability", 0.15))
        )
    if "tokenizer" in trainer_supported:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_supported:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    metrics = {
        "model_name_or_path": model_name,
        "adapter_path": adapter_path,
        "tokenizer_special_tokens": tokenizer_special_tokens_summary(tokenizer),
        "max_length": max_length,
        "splits": {},
        "regions": {},
        "lineages": {},
        "lineage_holdout": {},
    }

    for split, ds in tokenized.items():
        m = trainer.evaluate(eval_dataset=ds, metric_key_prefix=f"eval_{split}")
        loss_key = f"eval_{split}_loss"
        if loss_key in m:
            m[f"eval_{split}_perplexity"] = safe_perplexity(m[loss_key])
        metrics["splits"][split] = m

    if bool(cfg.get("validation", {}).get("eval_by_protein_region", True)):
        for split, raw_ds in raw_datasets.items():
            if "protein_region" not in raw_ds.column_names:
                continue
            regions = sorted(set(raw_ds["protein_region"]))
            for region in regions:
                subset = raw_ds.filter(lambda x: x["protein_region"] == region)
                if len(subset) == 0:
                    continue
                subset_tok = subset.map(tok_fn, batched=True, remove_columns=subset.column_names)
                m = trainer.evaluate(eval_dataset=subset_tok, metric_key_prefix=f"eval_{split}_{region}")
                loss_key = f"eval_{split}_{region}_loss"
                if loss_key in m:
                    m[f"eval_{split}_{region}_perplexity"] = safe_perplexity(m[loss_key])
                metrics["regions"][f"{split}:{region}"] = m

    if eval_by_lineage:
        for split, raw_ds in raw_datasets.items():
            if "lineage" not in raw_ds.column_names:
                LOGGER.warning("split=%s has no lineage column, skip lineage metrics.", split)
                continue

            lineage_values = raw_ds["lineage"]
            counts = Counter([x for x in lineage_values if x])
            selected = [(lin, c) for lin, c in counts.most_common(max(1, lineage_top_n)) if c >= lineage_min_count]
            metrics["lineages"][split] = {
                "lineage_counts_top": counts.most_common(max(20, lineage_top_n)),
                "selected_lineages": selected,
                "metrics": {},
            }
            for lineage, _cnt in selected:
                subset = raw_ds.filter(lambda x: x["lineage"] == lineage)
                if len(subset) == 0:
                    continue
                subset_tok = subset.map(tok_fn, batched=True, remove_columns=subset.column_names)
                lineage_label = sanitize_metric_label(lineage)
                prefix = f"eval_{split}_lineage_{lineage_label}"
                m = trainer.evaluate(eval_dataset=subset_tok, metric_key_prefix=prefix)
                loss_key = f"{prefix}_loss"
                if loss_key in m:
                    m[f"{prefix}_perplexity"] = safe_perplexity(m[loss_key])
                metrics["lineages"][split]["metrics"][lineage] = m

        holdout_roots = read_lineage_holdout_roots(lineage_holdout_list)
        if holdout_roots:
            metrics["lineage_holdout"]["roots"] = sorted(holdout_roots)
            metrics["lineage_holdout"]["splits"] = {}
            for split, raw_ds in raw_datasets.items():
                if "lineage" not in raw_ds.column_names:
                    continue
                subset = raw_ds.filter(lambda x: lineage_in_roots(x.get("lineage", ""), holdout_roots))
                if len(subset) == 0:
                    metrics["lineage_holdout"]["splits"][split] = {"n_samples": 0}
                    continue
                subset_tok = subset.map(tok_fn, batched=True, remove_columns=subset.column_names)
                prefix = f"eval_{split}_lineage_holdout"
                m = trainer.evaluate(eval_dataset=subset_tok, metric_key_prefix=prefix)
                loss_key = f"{prefix}_loss"
                if loss_key in m:
                    m[f"{prefix}_perplexity"] = safe_perplexity(m[loss_key])
                m["n_samples"] = len(subset)
                metrics["lineage_holdout"]["splits"][split] = m

    return metrics


def evaluate_main(
    cfg: dict,
    adapter_path: str | None,
    eval_files: Dict[str, str],
    output_file: str | None,
    eval_by_lineage: bool = False,
    lineage_top_n: int = 20,
    lineage_min_count: int = 1000,
    lineage_holdout_list: Optional[str] = None,
):
    exp_cfg = cfg.get("experiment", {})
    model_cfg = cfg.get("model", {})

    model_name = model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D")
    metrics = evaluate_model_on_files(
        cfg=cfg,
        model_name=model_name,
        eval_files=eval_files,
        adapter_path=adapter_path,
        eval_by_lineage=eval_by_lineage,
        lineage_top_n=lineage_top_n,
        lineage_min_count=lineage_min_count,
        lineage_holdout_list=lineage_holdout_list,
    )

    if output_file is None:
        output_file = os.path.join(exp_cfg.get("output_dir", str(paths.output_dir())), "eval_report.json")
    save_json(metrics, output_file)
    LOGGER.info("Saved evaluation report: %s", output_file)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = deep_update(cfg, parse_kv_overrides(args.override))

    output_dir = cfg.get("experiment", {}).get("output_dir", str(paths.output_dir()))
    log_path = setup_logging(output_dir=output_dir, log_name="eval_mlm.log")
    LOGGER.info("Log file: %s", log_path)

    eval_files = parse_eval_files(args.eval_file, cfg)
    evaluate_main(
        cfg,
        adapter_path=args.adapter_path,
        eval_files=eval_files,
        output_file=args.output_file,
        eval_by_lineage=bool(args.eval_by_lineage),
        lineage_top_n=int(args.lineage_top_n),
        lineage_min_count=int(args.lineage_min_count),
        lineage_holdout_list=args.lineage_holdout_list,
    )


if __name__ == "__main__":
    main()
