#!/usr/bin/env python
import argparse
import logging
import os
import sys
from typing import Dict, List, Tuple


from covevoagent.training.eval_mlm_perplexity import evaluate_model_on_files, parse_eval_files  # noqa: E402
from covevoagent.models.train_utils import deep_update, parse_kv_overrides, save_json, setup_logging  # noqa: E402
from covevoagent.config_loader import load_config
from covevoagent import paths


LOGGER = logging.getLogger("compare_mlm_variants")


def parse_args():
    parser = argparse.ArgumentParser(description="Compare MLM eval metrics across raw/adapter variants.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--eval_file", action="append", default=None, help="Format: split_name=/abs/path/file.tsv")
    parser.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Format: name=adapter_path . Use name=raw for base model (or empty path). Repeatable.",
    )
    parser.add_argument("--include_raw", action="store_true", help="Always include raw base model.")
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--eval_by_lineage", action="store_true")
    parser.add_argument("--lineage_top_n", type=int, default=20)
    parser.add_argument("--lineage_min_count", type=int, default=1000)
    parser.add_argument("--lineage_holdout_list", type=str, default=None)
    return parser.parse_args()


def parse_variants(variant_items: List[str] | None, include_raw: bool) -> List[Tuple[str, str | None]]:
    out: List[Tuple[str, str | None]] = []
    if include_raw:
        out.append(("raw", None))
    for item in variant_items or []:
        if "=" not in item:
            raise ValueError(f"Invalid --variant format: {item}. Expected name=path")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name:
            raise ValueError(f"Invalid --variant name in {item}")
        if name.lower() == "raw" or path == "" or path.lower() == "none":
            out.append((name, None))
        else:
            out.append((name, path))
    if not out:
        out.append(("raw", None))
    # dedup by name keep first
    dedup = []
    seen = set()
    for name, path in out:
        if name in seen:
            continue
        seen.add(name)
        dedup.append((name, path))
    return dedup


def extract_core_table(metrics_by_variant: Dict[str, Dict]) -> List[Dict]:
    rows = []
    for variant, payload in metrics_by_variant.items():
        splits = payload.get("splits", {})
        row = {"variant": variant}
        for split_name, m in splits.items():
            row[f"{split_name}_loss"] = m.get(f"eval_{split_name}_loss")
            row[f"{split_name}_perplexity"] = m.get(f"eval_{split_name}_perplexity")
        rows.append(row)
    return rows


def add_delta_vs_raw(output: Dict) -> None:
    by_name = {x["variant"]: x for x in output.get("summary_rows", [])}
    raw = by_name.get("raw")
    if raw is None:
        return
    for row in output.get("summary_rows", []):
        if row.get("variant") == "raw":
            continue
        for k, v in list(row.items()):
            if not (k.endswith("_loss") or k.endswith("_perplexity")):
                continue
            raw_v = raw.get(k)
            if isinstance(v, (int, float)) and isinstance(raw_v, (int, float)):
                row[f"{k}_delta_vs_raw"] = v - raw_v


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cfg = deep_update(cfg, parse_kv_overrides(args.override))

    output_dir = cfg.get("experiment", {}).get("output_dir", str(paths.output_dir()))
    log_path = setup_logging(output_dir=output_dir, log_name="compare_mlm_variants.log")
    LOGGER.info("Log file: %s", log_path)

    eval_files = parse_eval_files(args.eval_file, cfg)
    variants = parse_variants(args.variant, include_raw=bool(args.include_raw))
    model_name = cfg.get("model", {}).get("model_name_or_path", "facebook/esm2_t33_650M_UR50D")

    LOGGER.info("Eval files: %s", eval_files)
    LOGGER.info("Variants: %s", variants)

    by_variant: Dict[str, Dict] = {}
    for name, adapter_path in variants:
        LOGGER.info("Evaluating variant=%s adapter=%s", name, adapter_path)
        metrics = evaluate_model_on_files(
            cfg=cfg,
            model_name=model_name,
            eval_files=eval_files,
            adapter_path=adapter_path,
            eval_by_lineage=bool(args.eval_by_lineage),
            lineage_top_n=int(args.lineage_top_n),
            lineage_min_count=int(args.lineage_min_count),
            lineage_holdout_list=args.lineage_holdout_list,
        )
        by_variant[name] = metrics

    summary_rows = extract_core_table(by_variant)
    output = {
        "model_name_or_path": model_name,
        "eval_files": eval_files,
        "variants": [{"name": n, "adapter_path": p} for n, p in variants],
        "summary_rows": summary_rows,
        "metrics_by_variant": by_variant,
    }
    add_delta_vs_raw(output)

    output_file = args.output_file or os.path.join(output_dir, "compare_mlm_variants.json")
    save_json(output, output_file)
    LOGGER.info("Saved comparison report: %s", output_file)


if __name__ == "__main__":
    main()
