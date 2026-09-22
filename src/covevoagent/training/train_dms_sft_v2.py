#!/usr/bin/env python
import argparse
import inspect
import logging
import os
import sys
from typing import Any, Dict, Optional

import numpy as np
import torch
from transformers import EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments


from covevoagent.models.dms_sft import (  # noqa: E402
    DmsMultiAssayRegressor,
    DmsSftCollator,
    build_dms_splits,
    evaluate_dms_dataset,
    save_dms_sft_head_artifacts,
    save_prediction_rows,
)
from covevoagent.models.metrics import metric_pearson, metric_spearman  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    apply_lora,
    get_trainable_ratio,
    load_mlm_model,
    load_tokenizer,
    maybe_load_adapter,
    save_adapter,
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


LOGGER = logging.getLogger("train_dms_sft")


class DmsTrainer(Trainer):
    def _save(self, output_dir: Optional[str] = None, state_dict=None) -> None:
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        if state_dict is None:
            state_dict = self.model.state_dict()

        if hasattr(self.model, "config") and getattr(self.model, "config", None) is not None:
            config = getattr(self.model, "config", None)
            if hasattr(config, "save_pretrained"):
                config.save_pretrained(output_dir)

        processing = getattr(self, "processing_class", None)
        if processing is None:
            processing = getattr(self, "tokenizer", None)
        if processing is not None and hasattr(processing, "save_pretrained"):
            processing.save_pretrained(output_dir)

        torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))


def parse_args():
    parser = argparse.ArgumentParser(description="Train DMS supervised finetuning on top of ESM2 backbone / DAPT adapter.")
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
    return cfg


def ensure_deepspeed_dist_env(cfg: dict) -> None:
    dist_cfg = cfg.get("distributed", {})
    if not bool(dist_cfg.get("use_deepspeed", False)):
        return

    required = ["RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK"]
    missing = [k for k in required if k not in os.environ]
    if not missing:
        return

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("MASTER_ADDR", str(dist_cfg.get("master_addr", "127.0.0.1")))
    os.environ.setdefault("MASTER_PORT", str(dist_cfg.get("master_port", "29500")))
    LOGGER.warning(
        "DeepSpeed distributed env was incomplete (missing=%s). "
        "Filled single-process defaults to avoid MPI auto-discovery.",
        missing,
    )


def sync_accelerate_grad_accum_env(cfg: dict) -> None:
    dist_cfg = cfg.get("distributed", {})
    if not bool(dist_cfg.get("use_deepspeed", False)):
        return
    grad_acc = int(cfg.get("training", {}).get("gradient_accumulation_steps", 1))
    os.environ["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] = str(grad_acc)
    LOGGER.info("Set ACCELERATE_GRADIENT_ACCUMULATION_STEPS=%s", grad_acc)


def resolve_metric_for_best_model(val_cfg: dict) -> str:
    raw = str(val_cfg.get("early_stopping_metric", "eval_loss")).strip()
    if raw == "" or raw in {"loss", "eval_loss"}:
        return "eval_loss"
    if raw.startswith("eval_"):
        return raw
    return f"eval_{raw}"


class MetricAliasCallback(TrainerCallback):
    def __init__(self, metric_for_best_model: str):
        self.metric_for_best_model = metric_for_best_model

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return control
        if self.metric_for_best_model in metrics:
            return control
        if self.metric_for_best_model == "eval_loss" and "eval_mse" in metrics:
            metrics["eval_loss"] = metrics["eval_mse"]
        return control


def compute_regression_metrics(eval_pred):
    predictions = eval_pred.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    preds = np.asarray(predictions, dtype=np.float64).reshape(-1)
    labels = np.asarray(eval_pred.label_ids, dtype=np.float64).reshape(-1)
    mse = float(np.mean((preds - labels) ** 2)) if len(labels) else float("nan")
    mae = float(np.mean(np.abs(preds - labels))) if len(labels) else float("nan")
    return {
        "mse": mse,
        "mae": mae,
        "spearman": metric_spearman(labels, preds),
        "pearson": metric_pearson(labels, preds),
    }


def build_training_arguments(cfg: dict, do_eval: bool, seed: int) -> tuple[TrainingArguments, str]:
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

    cuda_available = torch.cuda.is_available()
    bf16_requested = bool(model_cfg.get("bf16", True))
    fp16_requested = bool(model_cfg.get("fp16", False))
    require_cuda = bool(model_cfg.get("require_cuda", True))

    bf16_supported = False
    if cuda_available and hasattr(torch.cuda, "is_bf16_supported"):
        try:
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_supported = False

    if not cuda_available and require_cuda:
        raise RuntimeError(
            "CUDA is not available in current process, but model.require_cuda=true. "
            "If you want a CPU smoke test, set --override model.require_cuda=false model.bf16=false."
        )

    bf16_enabled = bf16_requested and cuda_available and bf16_supported
    fp16_enabled = fp16_requested and cuda_available and not bf16_enabled

    metric_for_best_model = resolve_metric_for_best_model(val_cfg)
    set_if_supported("output_dir", exp_cfg.get("output_dir", str(paths.output_dir())))
    set_if_supported("do_train", True)
    set_if_supported("do_eval", do_eval)
    set_if_supported("num_train_epochs", float(tr_cfg.get("num_train_epochs", 5)))
    set_if_supported("max_steps", int(tr_cfg.get("max_steps", -1)))
    set_if_supported("learning_rate", float(tr_cfg.get("learning_rate", 2e-4)))
    set_if_supported("weight_decay", float(tr_cfg.get("weight_decay", 0.01)))
    set_if_supported("per_device_train_batch_size", int(tr_cfg.get("per_device_train_batch_size", 8)))
    set_if_supported("per_device_eval_batch_size", int(tr_cfg.get("per_device_eval_batch_size", 8)))
    set_if_supported("gradient_accumulation_steps", int(tr_cfg.get("gradient_accumulation_steps", 1)))
    set_if_supported("dataloader_num_workers", int(tr_cfg.get("dataloader_num_workers", 2)))
    set_if_supported("logging_steps", int(tr_cfg.get("logging_steps", 20)))
    set_if_supported("eval_steps", int(tr_cfg.get("eval_steps", 100)))
    set_if_supported("save_steps", int(tr_cfg.get("save_steps", 100)))
    set_if_supported("save_total_limit", int(tr_cfg.get("save_total_limit", 3)))
    set_if_supported("load_best_model_at_end", do_eval)
    set_if_supported("metric_for_best_model", metric_for_best_model if do_eval else None)
    set_if_supported("greater_is_better", bool(val_cfg.get("greater_is_better", False)) if do_eval else None)
    set_if_supported("bf16", bf16_enabled)
    set_if_supported("fp16", fp16_enabled)
    set_if_supported("gradient_checkpointing", bool(model_cfg.get("gradient_checkpointing", True)))
    set_if_supported("logging_dir", os.path.join(exp_cfg.get("output_dir", str(paths.output_dir())), "tb_logs"))
    set_if_supported(
        "ddp_find_unused_parameters",
        bool(dist_cfg.get("ddp_find_unused_parameters", True)),
    )
    set_if_supported("remove_unused_columns", False)
    set_if_supported("save_safetensors", False)
    use_deepspeed = bool(dist_cfg.get("use_deepspeed", False)) and cuda_available
    set_if_supported("deepspeed", dist_cfg.get("deepspeed_config") if use_deepspeed else None)
    set_if_supported("run_name", exp_cfg.get("name", "dms_sft"))
    set_if_supported("seed", seed)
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

    eval_strategy_value = "steps" if do_eval else "no"
    if "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = eval_strategy_value
    elif "eval_strategy" in supported:
        kwargs["eval_strategy"] = eval_strategy_value
    if "save_strategy" in supported:
        kwargs["save_strategy"] = "steps"

    return TrainingArguments(**kwargs), metric_for_best_model


def build_trainer_compat(
    model,
    training_args: TrainingArguments,
    train_dataset,
    eval_dataset,
    tokenizer,
    data_collator,
    callbacks,
) -> Trainer:
    sig = inspect.signature(DmsTrainer.__init__)
    supported = set(sig.parameters.keys())
    kwargs = {"model": model, "args": training_args}
    if "train_dataset" in supported:
        kwargs["train_dataset"] = train_dataset
    if "eval_dataset" in supported:
        kwargs["eval_dataset"] = eval_dataset
    if "data_collator" in supported:
        kwargs["data_collator"] = data_collator
    if "callbacks" in supported:
        kwargs["callbacks"] = callbacks
    if "compute_metrics" in supported:
        kwargs["compute_metrics"] = compute_regression_metrics
    if "tokenizer" in supported:
        kwargs["tokenizer"] = tokenizer
    elif "processing_class" in supported:
        kwargs["processing_class"] = tokenizer
    return DmsTrainer(**kwargs)


def _maybe_freeze_backbone(backbone_model, freeze_backbone: bool) -> None:
    if not freeze_backbone:
        return
    for param in backbone_model.parameters():
        param.requires_grad = False


def _label_stats_from_summary(summary: Dict[str, Any]):
    from covevoagent.models.dms_sft import LabelStats

    return {
        assay: LabelStats(
            mean=float(stats["mean"]),
            std=float(stats["std"]),
            count=int(stats["count"]),
        )
        for assay, stats in summary.get("label_stats", {}).items()
    }


def train_main(cfg: dict) -> None:
    exp_cfg = cfg.get("experiment", {})
    model_cfg = cfg.get("model", {})
    lora_cfg = cfg.get("lora", {})
    dms_cfg = cfg.get("dms", {})
    tr_cfg = cfg.get("training", {})
    val_cfg = cfg.get("validation", {})
    dist_cfg = cfg.get("distributed", {})

    output_dir = exp_cfg.get("output_dir", str(paths.output_dir()))
    ensure_dir(output_dir)

    ensure_deepspeed_dist_env(cfg)
    sync_accelerate_grad_accum_env(cfg)

    seed = int(exp_cfg.get("seed", 42))
    set_global_seed(seed)

    tokenizer = load_tokenizer(model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D"))
    dms_datasets, dms_summary = build_dms_splits(cfg, tokenizer=tokenizer)

    backbone_model = load_mlm_model(model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D"))
    if bool(model_cfg.get("gradient_checkpointing", True)):
        backbone_model.gradient_checkpointing_enable()

    adapter_path = lora_cfg.get("init_adapter_path") or lora_cfg.get("adapter_path")
    selected_targets = None
    if adapter_path:
        backbone_model = maybe_load_adapter(backbone_model, adapter_path, is_trainable=True)
        selected_targets = ["loaded_from_adapter"]
    elif bool(lora_cfg.get("enabled", True)):
        backbone_model, selected_targets, _ = apply_lora(
            model=backbone_model,
            lora_cfg=lora_cfg,
            fallback_target_modules=lora_cfg.get("fallback_target_modules", ["query", "value"]),
        )

    _maybe_freeze_backbone(backbone_model, freeze_backbone=bool(dms_cfg.get("freeze_backbone", False)))

    assay_to_id = dms_summary["assay_to_id"]
    label_stats = _label_stats_from_summary(dms_summary)
    model = DmsMultiAssayRegressor(
        backbone_model=backbone_model,
        num_assays=len(assay_to_id),
        hidden_size=int(backbone_model.config.hidden_size),
        head_dropout=float(dms_cfg.get("head_dropout", 0.1)),
        loss_type=str(dms_cfg.get("loss_type", "mse")),
        pooling=str(dms_cfg.get("pooling", "cls")),
    )
    trainable_ratio = get_trainable_ratio(model)

    do_eval = "valid" in dms_datasets and len(dms_datasets["valid"]) > 0
    training_args, metric_for_best_model = build_training_arguments(cfg=cfg, do_eval=do_eval, seed=seed)
    callbacks = []
    if do_eval and int(val_cfg.get("early_stopping_patience", 0)) > 0:
        callbacks.append(MetricAliasCallback(metric_for_best_model=metric_for_best_model))
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=int(val_cfg.get("early_stopping_patience", 5))))

    trainer = build_trainer_compat(
        model=model,
        training_args=training_args,
        train_dataset=dms_datasets["train"],
        eval_dataset=dms_datasets.get("valid") if do_eval else None,
        tokenizer=tokenizer,
        data_collator=DmsSftCollator(tokenizer),
        callbacks=callbacks,
    )

    resume_ckpt = tr_cfg.get("resume_from_checkpoint")
    train_output = trainer.train(resume_from_checkpoint=resume_ckpt)
    is_world_zero = True
    if hasattr(trainer, "is_world_process_zero"):
        is_world_zero = bool(trainer.is_world_process_zero())

    eval_outputs = {}
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = int(torch.distributed.get_world_size())
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    per_device_train_bs = int(tr_cfg.get("per_device_train_batch_size", 8))
    grad_acc_steps = int(tr_cfg.get("gradient_accumulation_steps", 1))
    effective_train_batch_size = per_device_train_bs * max(world_size, 1) * max(grad_acc_steps, 1)

    if is_world_zero:
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)

        run_final_evaluation = bool(tr_cfg.get("run_final_evaluation", True))
        normalize_labels_by_assay = bool(dms_cfg.get("normalize_labels_by_assay", True))
        if run_final_evaluation:
            for split_name in ["valid", "test", "train"]:
                if split_name not in dms_datasets:
                    continue
                split_eval = evaluate_dms_dataset(
                    model=trainer.model,
                    dataset=dms_datasets[split_name],
                    tokenizer=tokenizer,
                    assay_to_id=assay_to_id,
                    label_stats=label_stats,
                    normalize_labels_by_assay=normalize_labels_by_assay,
                    batch_size=int(tr_cfg.get("per_device_eval_batch_size", 8)),
                    device="cuda" if torch.cuda.is_available() else None,
                )
                pred_path = os.path.join(output_dir, f"dms_sft_predictions_{split_name}.tsv")
                save_prediction_rows(split_eval["prediction_rows"], pred_path)
                eval_outputs[split_name] = {
                    "metrics": {
                        "overall": split_eval["overall"],
                        "by_assay": split_eval["by_assay"],
                        "by_phenotype": split_eval["by_phenotype"],
                        "by_target": split_eval["by_target"],
                    },
                    "predictions_tsv": pred_path,
                }
        else:
            LOGGER.info("Skipping final train/valid/test evaluation because training.run_final_evaluation=false")

        save_dms_sft_head_artifacts(
            model=trainer.model,
            output_dir=output_dir,
            assay_to_id=assay_to_id,
            label_stats=label_stats,
            normalize_labels_by_assay=bool(dms_cfg.get("normalize_labels_by_assay", True)),
            extra_metadata={
                "selected_target_modules": selected_targets,
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
            },
        )

        if bool(lora_cfg.get("enabled", True)) or adapter_path:
            best_adapter_dir = os.path.join(output_dir, "best_adapter")
            ensure_dir(best_adapter_dir)
            save_adapter(trainer.model.backbone_model, best_adapter_dir)
            LOGGER.info("Saved SFT adapter-only weights to %s", best_adapter_dir)
        else:
            best_backbone_dir = os.path.join(output_dir, "best_backbone")
            ensure_dir(best_backbone_dir)
            trainer.model.backbone_model.save_pretrained(best_backbone_dir)
            LOGGER.info("Saved SFT backbone weights to %s", best_backbone_dir)

        final_report = {
            "train_result": {
                "train_loss": float(train_output.training_loss) if train_output is not None else None,
                "global_step": int(trainer.state.global_step),
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
            },
            "eval_result": eval_outputs,
            "dms_sft": {
                "num_assays": len(assay_to_id),
                "assay_to_id": assay_to_id,
                "normalize_labels_by_assay": bool(dms_cfg.get("normalize_labels_by_assay", True)),
                "loss_type": str(dms_cfg.get("loss_type", "mse")),
                "pooling": str(dms_cfg.get("pooling", "cls")),
            },
            "lora": {
                "enabled": bool(lora_cfg.get("enabled", True)),
                "init_adapter_path": adapter_path,
                "r": int(lora_cfg.get("r", 8)),
                "alpha": int(lora_cfg.get("alpha", 16)),
                "dropout": float(lora_cfg.get("dropout", 0.05)),
                "selected_target_modules": selected_targets,
                "trainable_parameters": trainable_ratio,
            },
            "experiment_info": {
                "model_name_or_path": model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D"),
                "effective_train_batch_size": effective_train_batch_size,
                "per_device_train_batch_size": per_device_train_bs,
                "per_device_eval_batch_size": int(tr_cfg.get("per_device_eval_batch_size", 8)),
                "gradient_accumulation_steps": grad_acc_steps,
                "world_size": world_size,
                "run_final_evaluation": run_final_evaluation,
                "metric_for_best_model": metric_for_best_model,
                "distributed_runtime": {
                    "use_deepspeed": bool(dist_cfg.get("use_deepspeed", False)),
                    "deepspeed_config": dist_cfg.get("deepspeed_config"),
                    "ddp_find_unused_parameters": bool(
                        dist_cfg.get("ddp_find_unused_parameters", True)
                    ),
                    "accelerate_gradient_accumulation_steps_env": os.environ.get(
                        "ACCELERATE_GRADIENT_ACCUMULATION_STEPS"
                    ),
                    "accelerate_mixed_precision_env": os.environ.get("ACCELERATE_MIXED_PRECISION"),
                },
                "precision": {
                    "bf16_requested": bool(model_cfg.get("bf16", True)),
                    "fp16_requested": bool(model_cfg.get("fp16", False)),
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_device_count_visible_per_process": (
                        torch.cuda.device_count() if torch.cuda.is_available() else 0
                    ),
                },
                "dms_dataset_summary": dms_summary,
            },
        }
        save_json(final_report, os.path.join(output_dir, "train_report_dms_sft.json"))
        LOGGER.info("DMS SFT training completed. report=%s", os.path.join(output_dir, "train_report_dms_sft.json"))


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

    log_name = "train_dms_sft.log" if is_main else f"train_dms_sft_rank{rank}.log"
    log_level = logging.INFO if is_main else logging.WARNING
    log_path = setup_logging(output_dir=output_dir, log_name=log_name, level=log_level)
    LOGGER.info("Using config: %s", args.config)
    LOGGER.info("Log file: %s", log_path)

    try:
        train_main(cfg)
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
