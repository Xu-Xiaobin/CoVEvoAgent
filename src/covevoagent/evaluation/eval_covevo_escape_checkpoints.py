#!/usr/bin/env python
"""Evaluate multiple v4 (Stage D/D3) Trainer checkpoints on the test split.

Mirrors eval_v3_checkpoints.py: each checkpoint's pytorch_model.bin holds the
full CoVEvoEscapeEncoder state; load it with strict=False over a model
built exactly like eval_dms_sft_v4_independent.py and evaluate test by-assay
Spearman (within-target escape). Used to pick the rank-optimal D3 checkpoint
(v3 precedent: eval_loss optimum != rank optimum).

Usage:
  python scripts/eval_v4_checkpoints.py \
      --model_dir output/dms_sft/dms_sft_v4_stageD3 \
      --checkpoints checkpoint-700 checkpoint-900 checkpoint-1000 checkpoint-1100 checkpoint-1200 \
      --output_dir output/dms_sft/dms_sft_v4_stageD3/eval_checkpoints \
      --config configs/covevo_escape_stageD3.yaml
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import torch


from covevoagent.training import eval_covevo_escape as ev  # reuse build/evaluate helpers
from covevoagent.models.covevo_escape import CoVEvoEscapeEncoder  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir, resolve_head_path, HEAD_COVEVO_ESCAPE,
)
from covevoagent.models.train_utils import deep_update, parse_kv_overrides, set_global_seed  # noqa: E402
from covevoagent.config_loader import load_config
from covevoagent import paths

LOGGER = logging.getLogger("eval_v4_checkpoints")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--config", default=str(paths.repo_root() / "src/covevoagent/training/configs/covevo_escape_stageD3.yaml"))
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
    ref_bundle = torch.load(resolve_head_path(model_dir, HEAD_COVEVO_ESCAPE), map_location="cpu", weights_only=False)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_tokenizer(cfg["model"]["model_name_or_path"])

    # resumable dataset cache: the tokenization build is ~15-20 min for large panels;
    # cache it once per output_dir so re-submissions skip the rebuild.
    cache_path = out / "datasets_cache.pt"
    if cache_path.exists():
        LOGGER.info("loading cached datasets from %s", cache_path)
        bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
        rows, datasets, assays, label_stats = (bundle["rows"], bundle["datasets"],
                                               bundle["assays"], bundle["label_stats"])
        targets, cols, fstats = bundle.get("targets"), bundle.get("cols"), bundle.get("fstats")
        if targets is None:
            targets = sorted({r["target"] for r in rows["train"]})
        if cols is None:
            cols = list(ref_bundle["feature_columns"])
            fstats = {}
    else:
        rows, datasets, assays, label_stats, targets, cols, fstats = ev.build_rows_and_datasets(cfg, tokenizer, ref_bundle)
        torch.save({"rows": rows, "datasets": datasets, "assays": assays,
                    "label_stats": label_stats, "targets": targets,
                    "cols": cols, "fstats": fstats}, cache_path)
        LOGGER.info("datasets cached -> %s", cache_path)

    summary = {}
    for ckpt in args.checkpoints:
        pred_done = (out / f"{ckpt}_predictions_test.tsv").exists()
        if pred_done:
            LOGGER.info("%s: predictions already present, skip", ckpt)
            continue
        ckpt_dir = model_dir / ckpt
        state = torch.load(ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)

        backbone = maybe_load_adapter(
            load_mlm_model(cfg["model"]["model_name_or_path"]),
            str(model_dir / "best_adapter"),
            is_trainable=False,
        )
        model = CoVEvoEscapeEncoder(backbone, len(assays), len(targets), len(cols) * 2, cfg["covevo"])
        missing, unexpected = model.load_state_dict(state, strict=False)
        LOGGER.info("%s: state loaded (missing=%d unexpected=%d)", ckpt, len(missing), len(unexpected))
        if unexpected:
            LOGGER.warning("%s: unexpected keys: %s", ckpt, unexpected[:5])
        model.to(device)

        preds, metrics = ev.evaluate_split(model, datasets["test"], rows["test"], tokenizer,
                                           assays, label_stats, args.batch_size, device)
        summary[ckpt] = {k: v for k, v in metrics.items() if k != "by_assay_target"}
        summary[ckpt]["by_assay"] = metrics["by_assay"]
        LOGGER.info("%s TEST overall spearman=%.4f | by_assay=%s",
                    ckpt, metrics["overall"]["spearman"],
                    {k: round(v["spearman"], 3) for k, v in metrics["by_assay"].items()})

        import csv as _csv
        pred_tsv = out / f"{ckpt}_predictions_test.tsv"
        with open(pred_tsv, "w", newline="") as fh:
            w = _csv.writer(fh, delimiter="\t")
            w.writerow(["variant_id", "target", "assay_name", "mutation", "position",
                        "score_true", "score_pred"])
            for r, pred in zip(rows["test"], preds):
                w.writerow([r["variant_id"], r["target"], r["assay_name"], r["mutation"],
                            r["position"], f"{r['score_raw']:.6f}", f"{pred:.6f}"])

    with open(out / "checkpoint_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    LOGGER.info("saved -> %s/checkpoint_summary.json", out)
    means = {k: round(sum(v["spearman"] for v in s["by_assay"].values()) / len(s["by_assay"]), 3)
             for k, s in summary.items()}
    LOGGER.info("mean by-assay spearman per checkpoint: %s", means)


if __name__ == "__main__":
    main()
