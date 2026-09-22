#!/usr/bin/env python
import argparse
import inspect
import json
import logging
import math
import os
import sys
from typing import Dict, Optional

import torch


from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments

from covevoagent.models.data import (  # noqa: E402
    build_data_collator,
    build_tokenize_fn,
    infer_max_length_from_tsv,
    load_hf_tsv_dataset,
)
from covevoagent.models.metrics import safe_perplexity  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    apply_lora,
    get_trainable_ratio,
    load_mlm_model,
    load_tokenizer,
    maybe_load_adapter,
    save_adapter,
    tokenizer_special_tokens_summary,
)
from covevoagent.models.train_utils import (  # noqa: E402
    deep_update,
    ensure_dir,

    parse_kv_overrides,
    save_json,
    set_global_seed,
    setup_logging,
)
from covevoagent.config_loader import load_config
from covevoagent import paths


LOGGER = logging.getLogger("train_mlm_lora")


def parse_args():
    parser = argparse.ArgumentParser(description="Train ESM2 MLM with LoRA for RBD DAPT.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--override",
        nargs="+",
        action="append",
        default=None,
        help="Dotted key overrides key=value. Supports repeated --override blocks.",
    )
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--deepspeed_config", type=str, default=None)
    parser.add_argument("--adapter_path", type=str, default=None, help="Optional adapter path for resumed/continued training")
    return parser.parse_args()


def apply_cli_overrides(cfg: dict, args) -> dict:
    if args.max_steps is not None:
        cfg.setdefault("training", {})["max_steps"] = args.max_steps
    if args.per_device_train_batch_size is not None:
        cfg.setdefault("training", {})["per_device_train_batch_size"] = args.per_device_train_batch_size
    if args.per_device_eval_batch_size is not None:
        cfg.setdefault("training", {})["per_device_eval_batch_size"] = args.per_device_eval_batch_size
    if args.resume_from_checkpoint is not None:
        cfg.setdefault("training", {})["resume_from_checkpoint"] = args.resume_from_checkpoint
    if args.deepspeed_config is not None:
        cfg.setdefault("distributed", {})["deepspeed_config"] = args.deepspeed_config
        cfg.setdefault("distributed", {})["use_deepspeed"] = True
    if args.adapter_path is not None:
        cfg.setdefault("lora", {})["adapter_path"] = args.adapter_path
    return cfg


def ensure_deepspeed_dist_env(cfg: dict) -> None:
    """
    DeepSpeed tries MPI discovery when any of these env vars are missing:
    RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT/LOCAL_RANK
    In some clusters MPI runtime is partial/broken, leading to MPI_Init_thread failure.
    This function fills missing keys for single-process fallback and logs clearly.
    """
    dist_cfg = cfg.get("distributed", {})
    if not bool(dist_cfg.get("use_deepspeed", False)):
        return

    required = ["RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK"]
    missing = [k for k in required if k not in os.environ]
    if not missing:
        return

    default_master_addr = str(dist_cfg.get("master_addr", "127.0.0.1"))
    default_master_port = str(dist_cfg.get("master_port", "29500"))

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", default_master_addr)
    os.environ.setdefault("MASTER_PORT", default_master_port)

    LOGGER.warning(
        "DeepSpeed distributed env was incomplete (missing=%s). "
        "Filled single-process defaults to avoid MPI auto-discovery. "
        "If you expect multi-GPU distributed training, launch with accelerate/deepspeed launcher.",
        missing,
    )


def sync_accelerate_grad_accum_env(cfg: dict) -> None:
    """
    Keep Accelerate GradientAccumulationPlugin in sync with TrainingArguments when using DeepSpeed.
    This avoids plugin=1 vs deepspeed=K mismatch warnings and ambiguity in effective batch size.
    """
    dist_cfg = cfg.get("distributed", {})
    if not bool(dist_cfg.get("use_deepspeed", False)):
        return
    tr_cfg = cfg.get("training", {})
    grad_acc = int(tr_cfg.get("gradient_accumulation_steps", 1))
    os.environ["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] = str(grad_acc)
    LOGGER.info("Set ACCELERATE_GRADIENT_ACCUMULATION_STEPS=%s for DeepSpeed consistency.", grad_acc)


def resolve_metric_for_best_model(val_cfg: dict, primary_eval_split: Optional[str]) -> str:
    """
    Map user-facing early_stopping_metric to a Trainer metric key.

    Examples:
      - eval_loss -> eval_loss
      - loss -> eval_loss
      - time_val_loss with primary_eval_split=time_val -> eval_loss
      - test_loss -> eval_test_loss
    """
    raw = str(val_cfg.get("early_stopping_metric", "eval_loss")).strip()
    if raw == "":
        return "eval_loss"
    if raw in {"loss", "eval_loss"}:
        return "eval_loss"
    if raw.startswith("eval_"):
        return raw
    if raw.endswith("_loss"):
        split_name = raw[: -len("_loss")]
        if primary_eval_split and split_name == primary_eval_split:
            return "eval_loss"
        return f"eval_{raw}"
    return f"eval_{raw}"


class EarlyStoppingMetricAliasCallback(TrainerCallback):
    """
    Make early-stopping robust when metric keys differ across trainer versions/prefixes.
    """

    def __init__(self, primary_eval_split: Optional[str], metric_for_best_model: str):
        self.primary_eval_split = primary_eval_split
        self.metric_for_best_model = metric_for_best_model

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return control
        target = self.metric_for_best_model
        if target in metrics:
            return control

        # Common alias: eval_<split>_loss <-> eval_loss.
        split_key = f"eval_{self.primary_eval_split}_loss" if self.primary_eval_split else None
        if target == "eval_loss" and split_key and split_key in metrics:
            metrics["eval_loss"] = metrics[split_key]
        elif target != "eval_loss" and "eval_loss" in metrics:
            metrics[target] = metrics["eval_loss"]
        return control


def load_split_datasets(cfg: dict):
    data_cfg = cfg.get("data", {})
    val_cfg = cfg.get("validation", {})
    train_path = data_cfg.get("prepared_train_tsv")
    enabled_splits = set(val_cfg.get("enabled_splits", []))

    if not train_path or not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Train TSV not found: {train_path}. "
            "Please run scripts/prepare_dataset.py first."
        )

    datasets_raw: Dict[str, object] = {}
    datasets_raw["train"] = load_hf_tsv_dataset(train_path, split_name="train")

    split_path_map = {
        "time_val": ("prepared_valid_tsv", data_cfg.get("prepared_valid_tsv")),
        "test": ("prepared_test_tsv", data_cfg.get("prepared_test_tsv")),
        "random_val": ("prepared_random_val_tsv", data_cfg.get("prepared_random_val_tsv")),
        "lineage_val": ("prepared_lineage_val_tsv", data_cfg.get("prepared_lineage_val_tsv")),
    }

    for split_name, (cfg_key, path) in split_path_map.items():
        if not path:
            if split_name in enabled_splits:
                LOGGER.warning(
                    "Validation split '%s' is enabled but file path is missing in config (data.%s).",
                    split_name,
                    cfg_key,
                )
            continue
        if not os.path.exists(path):
            if split_name in enabled_splits:
                LOGGER.warning("Validation split '%s' file not found: %s", split_name, path)
            continue
        datasets_raw[split_name] = load_hf_tsv_dataset(path, split_name=split_name)

    LOGGER.info(
        "Loaded datasets: %s",
        {k: len(v) for k, v in datasets_raw.items()},
    )
    return datasets_raw


def select_primary_eval_split(cfg: dict, split_datasets: Dict[str, object]) -> Optional[str]:
    val_cfg = cfg.get("validation", {})
    metric_name = str(val_cfg.get("early_stopping_metric", "time_val_loss"))
    if metric_name.endswith("_loss"):
        candidate = metric_name[: -len("_loss")]
        if candidate in split_datasets:
            return candidate

    if "time_val" in split_datasets:
        return "time_val"
    for candidate in ["random_val", "lineage_val", "test"]:
        if candidate in split_datasets:
            return candidate
    return None


def tokenize_dataset_dict(datasets_raw: Dict[str, object], tokenizer, cfg: dict):
    tok_cfg = cfg.get("tokenization", {})
    seq_col = str(cfg.get("data", {}).get("sequence_column", "sequence"))

    max_length_cfg = tok_cfg.get("max_length", "auto")
    if isinstance(max_length_cfg, str) and max_length_cfg.lower() == "auto":
        max_length = infer_max_length_from_tsv(
            cfg.get("data", {}).get("prepared_train_tsv"),
            sequence_column=seq_col,
            default_value=256,
            cap_value=1024,
        )
    else:
        max_length = int(max_length_cfg)

    LOGGER.info("Tokenization max_length=%s", max_length)
    tokenize_fn = build_tokenize_fn(
        tokenizer=tokenizer,
        max_length=max_length,
        sequence_column=seq_col,
        truncation=bool(tok_cfg.get("truncation", True)),
    )

    tokenized = {}
    for split_name, ds in datasets_raw.items():
        remove_cols = list(ds.column_names)
        tokenized[split_name] = ds.map(
            tokenize_fn,
            batched=True,
            remove_columns=remove_cols,
            desc=f"Tokenizing {split_name}",
        )
    return tokenized, max_length


def evaluate_by_region(trainer: Trainer, raw_eval_ds, tokenizer, cfg: dict, max_length: int, split_name: str) -> Dict[str, float]:
    if "protein_region" not in raw_eval_ds.column_names:
        LOGGER.warning("protein_region column not found in %s; skip region-level metrics.", split_name)
        return {}

    regions = sorted(set(raw_eval_ds["protein_region"]))
    out = {}
    for region in regions:
        region_subset = raw_eval_ds.filter(lambda x: x["protein_region"] == region)
        if len(region_subset) == 0:
            continue
        tok_fn = build_tokenize_fn(
            tokenizer=tokenizer,
            max_length=max_length,
            sequence_column=str(cfg.get("data", {}).get("sequence_column", "sequence")),
            truncation=True,
        )
        tok_ds = region_subset.map(tok_fn, batched=True, remove_columns=region_subset.column_names)
        m = trainer.evaluate(eval_dataset=tok_ds, metric_key_prefix=f"eval_{split_name}_{region}")
        key = f"eval_{split_name}_{region}_loss"
        if key in m:
            out[key] = m[key]
            out[f"eval_{split_name}_{region}_perplexity"] = safe_perplexity(m[key])
    return out


def build_training_arguments(
    cfg: dict,
    do_eval: bool,
    seed: int,
    primary_eval_split: Optional[str],
) -> tuple[TrainingArguments, str]:
    exp_cfg = cfg.get("experiment", {})
    model_cfg = cfg.get("model", {})
    tr_cfg = cfg.get("training", {})
    val_cfg = cfg.get("validation", {})
    dist_cfg = cfg.get("distributed", {})

    sig = inspect.signature(TrainingArguments.__init__)
    supported = set(sig.parameters.keys())
    kwargs = {}

    def set_if_supported(name: str, value):
        if name in supported:
            kwargs[name] = value

    # Device and precision preflight.
    cuda_available = torch.cuda.is_available()
    cuda_device_count = torch.cuda.device_count() if cuda_available else 0
    bf16_requested = bool(model_cfg.get("bf16", True))
    fp16_requested = bool(model_cfg.get("fp16", False))
    allow_fp16_fallback = bool(model_cfg.get("allow_fp16_fallback", True))
    require_cuda = bool(model_cfg.get("require_cuda", True))

    bf16_supported = False
    if cuda_available:
        if hasattr(torch.cuda, "is_bf16_supported"):
            try:
                bf16_supported = bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_supported = False
        else:
            # Conservative fallback for very old torch versions.
            major, _minor = torch.cuda.get_device_capability(0)
            bf16_supported = major >= 8

    if not cuda_available and require_cuda:
        raise RuntimeError(
            "CUDA is not available in current process, but model.require_cuda=true.\n"
            "Please check GPU visibility and launch method, for example:\n"
            "  1) nvidia-smi\n"
            "  2) python -c \"import torch; print(torch.cuda.is_available(), torch.cuda.device_count())\"\n"
            "  3) accelerate launch --num_processes 4 ...\n"
            "If you intentionally want CPU debug mode, set --override model.require_cuda=false model.bf16=false."
        )

    bf16_enabled = bf16_requested
    fp16_enabled = fp16_requested
    if bf16_requested and not cuda_available:
        LOGGER.warning("bf16 requested but CUDA unavailable; disable bf16.")
        bf16_enabled = False
    if bf16_requested and cuda_available and not bf16_supported:
        LOGGER.warning("bf16 requested but not supported on current CUDA device/runtime; disable bf16.")
        bf16_enabled = False
        if allow_fp16_fallback:
            fp16_enabled = True
            LOGGER.warning("Fallback to fp16 is enabled; use fp16=true.")

    # Prevent invalid cpu+fp16 path.
    if not cuda_available:
        fp16_enabled = False

    LOGGER.info(
        "Precision/device preflight: cuda_available=%s cuda_device_count=%s bf16_requested=%s bf16_supported=%s "
        "bf16_enabled=%s fp16_enabled=%s require_cuda=%s",
        cuda_available,
        cuda_device_count,
        bf16_requested,
        bf16_supported,
        bf16_enabled,
        fp16_enabled,
        require_cuda,
    )

    metric_for_best_model = resolve_metric_for_best_model(val_cfg, primary_eval_split=primary_eval_split)
    LOGGER.info(
        "Early stopping metric mapping: configured=%s resolved=%s primary_eval_split=%s",
        val_cfg.get("early_stopping_metric", "eval_loss"),
        metric_for_best_model,
        primary_eval_split,
    )

    # Core args.
    set_if_supported("output_dir", exp_cfg.get("output_dir", str(paths.output_dir())))
    set_if_supported("do_train", True)
    set_if_supported("do_eval", do_eval)
    set_if_supported("num_train_epochs", float(tr_cfg.get("num_train_epochs", 3)))
    set_if_supported("max_steps", int(tr_cfg.get("max_steps", -1)))
    set_if_supported("learning_rate", float(tr_cfg.get("learning_rate", 2e-4)))
    set_if_supported("weight_decay", float(tr_cfg.get("weight_decay", 0.01)))
    set_if_supported("per_device_train_batch_size", int(tr_cfg.get("per_device_train_batch_size", 8)))
    set_if_supported("per_device_eval_batch_size", int(tr_cfg.get("per_device_eval_batch_size", 8)))
    set_if_supported("gradient_accumulation_steps", int(tr_cfg.get("gradient_accumulation_steps", 1)))
    set_if_supported("dataloader_num_workers", int(tr_cfg.get("dataloader_num_workers", 4)))
    set_if_supported("logging_steps", int(tr_cfg.get("logging_steps", 20)))
    set_if_supported("eval_steps", int(tr_cfg.get("eval_steps", 500)))
    set_if_supported("save_steps", int(tr_cfg.get("save_steps", 500)))
    set_if_supported("save_total_limit", int(tr_cfg.get("save_total_limit", 3)))
    set_if_supported("load_best_model_at_end", do_eval)
    set_if_supported("metric_for_best_model", metric_for_best_model if do_eval else None)
    set_if_supported("greater_is_better", bool(val_cfg.get("greater_is_better", False)) if do_eval else None)
    set_if_supported("bf16", bf16_enabled)
    set_if_supported("fp16", fp16_enabled)
    set_if_supported("gradient_checkpointing", bool(model_cfg.get("gradient_checkpointing", True)))
    set_if_supported("logging_dir", os.path.join(exp_cfg.get("output_dir", str(paths.output_dir())), "tb_logs"))
    set_if_supported("ddp_find_unused_parameters", False)
    set_if_supported("remove_unused_columns", True)
    use_deepspeed = bool(dist_cfg.get("use_deepspeed", False))
    if use_deepspeed and not cuda_available:
        LOGGER.warning("DeepSpeed requested but CUDA unavailable; disable deepspeed for this run.")
        use_deepspeed = False
    set_if_supported("deepspeed", dist_cfg.get("deepspeed_config") if use_deepspeed else None)
    set_if_supported("run_name", exp_cfg.get("name", "esm_rbd_dapt"))
    set_if_supported("seed", seed)
    # Some versions support this, some don't.
    set_if_supported("overwrite_output_dir", False)
    if not cuda_available:
        set_if_supported("use_cpu", True)
        set_if_supported("no_cuda", True)

    report_to = exp_cfg.get("report_to", "tensorboard")
    if report_to in [None, "none", "None"]:
        report_to_list = []
    elif isinstance(report_to, str):
        report_to_list = [report_to]
    else:
        report_to_list = list(report_to)
    set_if_supported("report_to", report_to_list)

    # Strategy argument names changed across versions.
    eval_strategy_value = "steps" if do_eval else "no"
    save_strategy_value = "steps"
    if "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = eval_strategy_value
    elif "eval_strategy" in supported:
        kwargs["eval_strategy"] = eval_strategy_value

    if "save_strategy" in supported:
        kwargs["save_strategy"] = save_strategy_value

    LOGGER.info("TrainingArguments compatibility: supported=%d used=%d", len(supported), len(kwargs))
    return TrainingArguments(**kwargs), metric_for_best_model


def build_trainer_compat(
    model,
    training_args: TrainingArguments,
    tokenized_datasets: Dict[str, object],
    do_eval: bool,
    primary_eval_split: Optional[str],
    tokenizer,
    data_collator,
    callbacks,
) -> Trainer:
    sig = inspect.signature(Trainer.__init__)
    supported = set(sig.parameters.keys())

    kwargs = {
        "model": model,
        "args": training_args,
    }
    if "train_dataset" in supported:
        kwargs["train_dataset"] = tokenized_datasets["train"]
    if "eval_dataset" in supported:
        kwargs["eval_dataset"] = tokenized_datasets[primary_eval_split] if do_eval else None
    if "data_collator" in supported:
        kwargs["data_collator"] = data_collator
    if "callbacks" in supported:
        kwargs["callbacks"] = callbacks

    # transformers APIs changed from `tokenizer` -> `processing_class` in newer versions.
    if "tokenizer" in supported:
        kwargs["tokenizer"] = tokenizer
    elif "processing_class" in supported:
        kwargs["processing_class"] = tokenizer

    LOGGER.info("Trainer compatibility: supported=%d used=%d", len(supported), len(kwargs))
    return Trainer(**kwargs)


def train_main(cfg: dict) -> None:
    exp_cfg = cfg.get("experiment", {})
    model_cfg = cfg.get("model", {})
    lora_cfg = cfg.get("lora", {})
    tr_cfg = cfg.get("training", {})
    val_cfg = cfg.get("validation", {})
    dist_cfg = cfg.get("distributed", {})

    output_dir = exp_cfg.get("output_dir", str(paths.output_dir()))
    ensure_dir(output_dir)

    ensure_deepspeed_dist_env(cfg)
    sync_accelerate_grad_accum_env(cfg)

    seed = int(exp_cfg.get("seed", 42))
    set_global_seed(seed)

    raw_datasets = load_split_datasets(cfg)
    tokenizer = load_tokenizer(model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D"))
    LOGGER.info("Tokenizer special tokens: %s", tokenizer_special_tokens_summary(tokenizer))

    tokenized_datasets, max_length = tokenize_dataset_dict(raw_datasets, tokenizer=tokenizer, cfg=cfg)

    model = load_mlm_model(model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D"))

    if bool(model_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()

    selected_targets = None
    trainable_ratio = get_trainable_ratio(model)

    adapter_path = lora_cfg.get("adapter_path")
    if adapter_path:
        # Resume from an existing adapter without injecting a second LoRA stack.
        model = maybe_load_adapter(model, adapter_path, is_trainable=True)
        selected_targets = ["loaded_from_adapter"]
        trainable_ratio = get_trainable_ratio(model)
    elif bool(lora_cfg.get("enabled", True)):
        model, selected_targets, trainable_ratio = apply_lora(
            model=model,
            lora_cfg=lora_cfg,
            fallback_target_modules=lora_cfg.get("fallback_target_modules", ["query", "value"]),
        )

    primary_eval_split = select_primary_eval_split(cfg, raw_datasets)
    do_eval = primary_eval_split is not None
    if do_eval:
        LOGGER.info("Primary eval split=%s", primary_eval_split)

    training_args, metric_for_best_model = build_training_arguments(
        cfg=cfg,
        do_eval=do_eval,
        seed=seed,
        primary_eval_split=primary_eval_split,
    )

    data_collator = build_data_collator(tokenizer, mlm_probability=float(cfg.get("tokenization", {}).get("mlm_probability", 0.15)))

    callbacks = []
    if do_eval and int(val_cfg.get("early_stopping_patience", 0)) > 0:
        callbacks.append(
            EarlyStoppingMetricAliasCallback(
                primary_eval_split=primary_eval_split,
                metric_for_best_model=metric_for_best_model,
            )
        )
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=int(val_cfg.get("early_stopping_patience", 5)),
            )
        )

    trainer = build_trainer_compat(
        model=model,
        training_args=training_args,
        tokenized_datasets=tokenized_datasets,
        do_eval=do_eval,
        primary_eval_split=primary_eval_split,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    resume_ckpt = tr_cfg.get("resume_from_checkpoint")
    train_output = trainer.train(resume_from_checkpoint=resume_ckpt)
    is_world_zero = True
    if hasattr(trainer, "is_world_process_zero"):
        is_world_zero = bool(trainer.is_world_process_zero())
    if is_world_zero:
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)

    # Save adapter-only checkpoint when model is PEFT.
    if bool(lora_cfg.get("save_adapter_only", True)) and is_world_zero:
        best_adapter_dir = os.path.join(output_dir, "best_adapter")
        ensure_dir(best_adapter_dir)
        save_adapter(trainer.model, best_adapter_dir)
        LOGGER.info("Saved adapter-only weights to %s", best_adapter_dir)

    eval_summary = {}
    for split_name, tok_ds in tokenized_datasets.items():
        if split_name == "train":
            continue
        metrics = trainer.evaluate(eval_dataset=tok_ds, metric_key_prefix=f"eval_{split_name}")
        loss_key = f"eval_{split_name}_loss"
        if loss_key in metrics:
            metrics[f"eval_{split_name}_perplexity"] = safe_perplexity(metrics[loss_key])
        eval_summary.update(metrics)

    if bool(val_cfg.get("eval_by_protein_region", True)):
        for split_name, raw_ds in raw_datasets.items():
            if split_name == "train":
                continue
            region_metrics = evaluate_by_region(
                trainer=trainer,
                raw_eval_ds=raw_ds,
                tokenizer=tokenizer,
                cfg=cfg,
                max_length=max_length,
                split_name=split_name,
            )
            eval_summary.update(region_metrics)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    per_device_train_bs = int(tr_cfg.get("per_device_train_batch_size", 8))
    grad_acc_steps = int(tr_cfg.get("gradient_accumulation_steps", 1))
    effective_train_batch_size = per_device_train_bs * max(world_size, 1) * max(grad_acc_steps, 1)

    split_sizes = {k: len(v) for k, v in raw_datasets.items()}
    profile_row_cap = int(exp_cfg.get("report_max_rows_for_profile", 500000))
    split_date_ranges = {}
    split_lineage_top10 = {}
    for split_name, ds in raw_datasets.items():
        if len(ds) > profile_row_cap:
            split_date_ranges[split_name] = {"skipped_reason": f"num_rows>{profile_row_cap}"}
            split_lineage_top10[split_name] = {"skipped_reason": f"num_rows>{profile_row_cap}"}
            continue
        cols = set(ds.column_names)
        if "collection_date" in cols:
            dates = [d for d in ds["collection_date"] if d]
            split_date_ranges[split_name] = {
                "min": min(dates) if dates else None,
                "max": max(dates) if dates else None,
            }
        if "lineage" in cols:
            c = {}
            for x in ds["lineage"]:
                if x:
                    c[x] = c.get(x, 0) + 1
            split_lineage_top10[split_name] = dict(sorted(c.items(), key=lambda kv: kv[1], reverse=True)[:10])

    final_report = {
        "train_result": {
            "train_loss": float(train_output.training_loss) if train_output is not None else None,
            "global_step": int(trainer.state.global_step),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
        },
        "eval_result": eval_summary,
        "lora": {
            "enabled": bool(lora_cfg.get("enabled", True)),
            "r": int(lora_cfg.get("r", 8)),
            "alpha": int(lora_cfg.get("alpha", 16)),
            "dropout": float(lora_cfg.get("dropout", 0.05)),
            "train_lm_head": bool(lora_cfg.get("train_lm_head", False)),
            "selected_target_modules": selected_targets,
            "trainable_parameters": trainable_ratio,
        },
        "max_length": max_length,
        "tokenizer_special_tokens": tokenizer_special_tokens_summary(tokenizer),
        "experiment_info": {
            "model_name_or_path": model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D"),
            "precision": {
                "bf16_requested": bool(model_cfg.get("bf16", True)),
                "fp16_requested": bool(model_cfg.get("fp16", False)),
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            },
            "effective_train_batch_size": effective_train_batch_size,
            "per_device_train_batch_size": per_device_train_bs,
            "gradient_accumulation_steps": grad_acc_steps,
            "world_size": world_size,
            "distributed_runtime": {
                "use_deepspeed": bool(dist_cfg.get("use_deepspeed", False)),
                "deepspeed_config": dist_cfg.get("deepspeed_config"),
                "accelerate_gradient_accumulation_steps_env": os.environ.get(
                    "ACCELERATE_GRADIENT_ACCUMULATION_STEPS"
                ),
                "accelerate_mixed_precision_env": os.environ.get("ACCELERATE_MIXED_PRECISION"),
            },
            "data_files": {
                "prepared_train_tsv": cfg.get("data", {}).get("prepared_train_tsv"),
                "prepared_valid_tsv": cfg.get("data", {}).get("prepared_valid_tsv"),
                "prepared_test_tsv": cfg.get("data", {}).get("prepared_test_tsv"),
            },
            "qc": {
                "require_mapping_complete": bool(cfg.get("qc", {}).get("require_mapping_complete", False)),
                "deduplicate_by": cfg.get("qc", {}).get("deduplicate_by"),
            },
            "dataset_sizes": split_sizes,
            "dataset_date_ranges": split_date_ranges,
            "dataset_lineage_top10": split_lineage_top10,
            "metric_for_best_model": metric_for_best_model,
        },
    }

    report_path = os.path.join(output_dir, "train_report.json")
    if is_world_zero:
        save_json(final_report, report_path)
        LOGGER.info("Training completed. report=%s", report_path)
        LOGGER.info("Best checkpoint: %s", trainer.state.best_model_checkpoint)


def main():
    args = parse_args()

    cfg = load_config(args.config)
    override_items = []
    if args.override:
        for group in args.override:
            override_items.extend(group)
    cfg = deep_update(cfg, parse_kv_overrides(override_items))
    cfg = apply_cli_overrides(cfg, args)

    output_dir = cfg.get("experiment", {}).get("output_dir", str(paths.output_dir()))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0
    if is_main:
        ensure_dir(output_dir)
        save_json(cfg, os.path.join(output_dir, "resolved_config.json"))
    log_name = "train_mlm_lora.log" if is_main else f"train_mlm_lora_rank{rank}.log"
    log_level = logging.INFO if is_main else logging.WARNING
    log_path = setup_logging(output_dir=output_dir, log_name=log_name, level=log_level)
    LOGGER.info("Using config: %s", args.config)
    LOGGER.info("Log file: %s", log_path)

    try:
        train_main(cfg)
    finally:
        # Avoid NCCL process-group warning on some clusters/runtimes.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
