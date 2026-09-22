#!/usr/bin/env python
import argparse
import json
import logging
import os
import sys

import torch


from covevoagent.models.dms_scoring import score_dms_table  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir,
)
from covevoagent.models.train_utils import deep_update, parse_kv_overrides, save_json, setup_logging  # noqa: E402
from covevoagent.config_loader import load_config
from covevoagent import paths


LOGGER = logging.getLogger("score_dms_pllr")


def parse_args():
    parser = argparse.ArgumentParser(description="Score DMS data with zero-shot PLLR.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--override", nargs="*", default=None)
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--dms_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    parser.add_argument("--metrics_output", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    cfg = {}
    if args.config:
        cfg = load_config(args.config)
        cfg = deep_update(cfg, parse_kv_overrides(args.override))

    exp_cfg = cfg.get("experiment", {})
    dms_cfg = cfg.get("dms", {})
    model_cfg = cfg.get("model", {})

    output_dir = exp_cfg.get("output_dir", str(paths.output_dir()))
    log_path = setup_logging(output_dir=output_dir, log_name="score_dms_pllr.log")
    LOGGER.info("Log file: %s", log_path)

    model_name = args.model_name_or_path or model_cfg.get("model_name_or_path", "facebook/esm2_t33_650M_UR50D")
    adapter_path = args.adapter_path
    dms_file = args.dms_file or dms_cfg.get("dms_file")

    if not dms_file:
        LOGGER.warning(
            "No DMS file provided. Set --dms_file or dms.dms_file in config. "
            "Skip scoring and exit without error."
        )
        return

    if args.output_file:
        output_file = args.output_file
    else:
        output_file = os.path.join(output_dir, "dms_pllr_scores.tsv")

    if args.metrics_output:
        metrics_output = args.metrics_output
    else:
        metrics_output = os.path.join(output_dir, "dms_pllr_metrics.json")

    tokenizer = load_tokenizer(model_name)
    model = load_mlm_model(model_name)
    if adapter_path:
        model = maybe_load_adapter(model, adapter_path, is_trainable=False)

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

    metrics = score_dms_table(
        model=model,
        tokenizer=tokenizer,
        dms_file=dms_file,
        output_file=output_file,
        column_map=column_map,
        coordinate_system=dms_cfg.get("coordinate_system", "spike_1based"),
        rbd_start_1based=int(cfg.get("data", {}).get("rbd_start_1based", 319)),
        single_mutation_only=bool(dms_cfg.get("single_mutation_only", True)),
        device="cuda" if torch.cuda.is_available() else None,
    )

    save_json(metrics, metrics_output)
    LOGGER.info("DMS scoring completed. scores=%s metrics=%s", output_file, metrics_output)
    LOGGER.info("Metrics: %s", json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
