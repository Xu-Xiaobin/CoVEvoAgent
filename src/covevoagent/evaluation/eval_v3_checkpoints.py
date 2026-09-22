#!/usr/bin/env python
"""G20/G21 support — evaluate multiple v3 checkpoints on the test split.

For each checkpoint dir (containing a Trainer-saved pytorch_model.bin with the
full MutationEffectEncoder state), extract heads/embeddings and evaluate test
Spearman, mirroring eval_dms_sft_v3_independent.py. Used to pick the
rank-optimal v3 checkpoint without retraining.

Usage:
  python scripts/eval_v3_checkpoints.py \
      --model_dir output/dms_sft/dms_sft_v3_muteffect_20260624_1529 \
      --checkpoints checkpoint-300 checkpoint-700 checkpoint-800 \
      --output_dir output/dms_sft/dms_sft_v3_muteffect_20260624_1529/eval_checkpoints
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch


from covevoagent.training import eval_dms_sft_v3 as ev  # reuse build_rows/evaluate helpers
from covevoagent.models.dms_sft_v3 import MutationEffectEncoder  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir, resolve_head_path, HEAD_V3,
)
from covevoagent.models.train_utils import deep_update, parse_kv_overrides, set_global_seed  # noqa: E402
from covevoagent.config_loader import load_config
from covevoagent import paths

LOGGER = logging.getLogger("eval_v3_checkpoints")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--config", default=str(paths.repo_root() / "src/covevoagent/training/configs/sft_v3_muteffect.yaml"))
    p.add_argument("--device", default=None)
    p.add_argument("--batch_size", type=int, default=16)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
                        handlers=[logging.FileHandler(out / "eval_checkpoints.log"),
                                  logging.StreamHandler(sys.stdout)])

    cfg = deep_update(load_config(args.config), parse_kv_overrides([]))
    set_global_seed(int(cfg["experiment"].get("seed", 42)))
    model_dir = Path(args.model_dir)
    ref_bundle = torch.load(resolve_head_path(model_dir, HEAD_V3), map_location="cpu", weights_only=False)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_tokenizer(cfg["model"]["model_name_or_path"])
    rows, datasets, assays, label_stats, targets, cols, fstats = ev.build_rows_and_datasets(cfg, tokenizer, ref_bundle)

    summary = {}
    for ckpt in args.checkpoints:
        ckpt_dir = model_dir / ckpt
        state = torch.load(ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
        # build head bundle from checkpoint state (metadata from reference bundle)
        bundle = dict(ref_bundle)
        bundle["heads"] = {k[len("heads."):]: v for k, v in state.items() if k.startswith("heads.")}
        bundle["assay_embedding"] = {"weight": state["assay_embedding.weight"]}
        bundle["target_embedding"] = {"weight": state["target_embedding.weight"]}
        # backbone adapter state
        adapter_state = {k[len("backbone_model."):]: v for k, v in state.items() if k.startswith("backbone_model.")}

        backbone = load_mlm_model(cfg["model"]["model_name_or_path"])
        from peft import get_peft_model, LoraConfig, TaskType
        from covevoagent.models.model import infer_present_suffixes, list_linear_module_names
        lora_cfg = {"r": 8, "alpha": 16, "dropout": 0.05, "bias": "none"}
        targets_mod = infer_present_suffixes(list_linear_module_names(backbone), ["query", "key", "value", "dense"])
        peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                              task_type=TaskType.FEATURE_EXTRACTION, target_modules=targets_mod)
        backbone = get_peft_model(backbone, peft_cfg)
        missing, unexpected = backbone.load_state_dict(adapter_state, strict=False)
        LOGGER.info("%s: adapter loaded (missing=%d unexpected=%d)", ckpt, len(missing), len(unexpected))
        # filter missing to lora_A/B of injected modules only
        real_missing = [m for m in missing if not any(t in m for t in targets_mod)]
        if real_missing:
            LOGGER.warning("real missing: %s", real_missing[:5])

        model = MutationEffectEncoder(backbone, len(assays), len(targets), len(cols) * 2, cfg["v3"])
        model.heads.load_state_dict(bundle["heads"])
        model.assay_embedding.load_state_dict(bundle["assay_embedding"])
        model.target_embedding.load_state_dict(bundle["target_embedding"])
        model.to(device)

        preds, metrics = ev.evaluate_split(model, datasets["test"], rows["test"], tokenizer,
                                           assays, label_stats, args.batch_size, device)
        # save test predictions (for G20/G21 v3 rows)
        import csv as _csv
        pred_tsv = out / f"{ckpt}_predictions_test.tsv"
        with open(pred_tsv, "w", newline="") as fh:
            w = _csv.writer(fh, delimiter="\t")
            w.writerow(["variant_id", "target", "assay_name", "mutation", "position",
                        "score_true", "score_pred"])
            for r, p in zip(rows["test"], preds):
                w.writerow([r["variant_id"], r["target"], r["assay_name"], r["mutation"],
                            r["position"], f"{r['score_raw']:.6f}", f"{p:.6f}"])
        LOGGER.info("%s: predictions saved -> %s", ckpt, pred_tsv)
        summary[ckpt] = metrics
        LOGGER.info("%s TEST overall spearman=%.4f | by_assay=%s",
                    ckpt, metrics["overall"]["spearman"],
                    {k: round(v["spearman"], 3) for k, v in metrics["by_assay"].items()})

    with open(out / "checkpoint_comparison.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    LOGGER.info("saved %s", out / "checkpoint_comparison.json")


if __name__ == "__main__":
    main()
