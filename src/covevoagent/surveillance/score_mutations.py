#!/usr/bin/env python
"""G11 — Step B: score train-era RBD mutations with the v3 DMS SFT model.

For each mutation (Spike 1-based position in 331-531, from
`train_era_mutations.tsv`):
  1. mutant RBD = Wuhan-Hu-1 RBD with the substitution applied
  2. PLLR features: raw ESM2 + DAPT adapter masked-LM log-likelihood at the site
  3. physicochemical + site-prior features (same schema as v3 training)
  4. v3 prediction for ACE2 binding / RBD expression / LY-CoV1404 escape
     (Wuhan-Hu-1 target)

Outputs -> output/fitness_forecast/mutation_scores.tsv
"""
import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


from covevoagent.models.dms_scoring import MutationSpec, score_single_mutation_pllr  # noqa: E402
from covevoagent.models.covevo import CoVEvoEncoder, PairedDmsCollator, PairedDmsDataset  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir, resolve_head_path, HEAD_COVEVO,
)
from covevoagent.config_loader import load_config  # noqa: E402
from covevoagent.config_loader import load_config
from covevoagent import paths

OUT_DIR = paths.output_dir() / "fitness_forecast"
BASE_MODEL = str(paths.esm2_base_dir())
DAPT_ADAPTER = paths.models_dir() / "checkpoints/dapt_rbd_2022"
COVEVO_MODEL_DIR = paths.models_dir() / "checkpoints/covevo_c1300"
COVEVO_CONFIG = paths.repo_root() / "src/covevoagent/training/configs/covevo_muteffect.yaml"
ESCAPE_CSV = Path((str(paths.data_dir()) + '/dms/Starr_LYCoV1404_escape_long_format_data_v2.csv'))

# (charge, hydrophobicity, volume, polarity) — same table as prepare_dms_v3_features.py
AA = {
    "A": (0, 1.8, 88.6, 8.1), "R": (1, -4.5, 173.4, 10.5), "N": (0, -3.5, 114.1, 11.6),
    "D": (-1, -3.5, 111.1, 13.0), "C": (0, 2.5, 108.5, 5.5), "Q": (0, -3.5, 143.8, 10.5),
    "E": (-1, -3.5, 138.4, 12.3), "G": (0, -0.4, 60.1, 9.0), "H": (0.1, -3.2, 153.2, 10.4),
    "I": (0, 4.5, 166.7, 5.2), "L": (0, 3.8, 166.7, 4.9), "K": (1, -3.9, 168.6, 11.3),
    "M": (0, 1.9, 162.9, 5.7), "F": (0, 2.8, 189.9, 5.2), "P": (0, -1.6, 112.7, 8.0),
    "S": (0, -0.8, 89.0, 9.2), "T": (0, -0.7, 116.1, 8.6), "W": (0, -0.9, 227.8, 5.4),
    "Y": (0, -1.3, 193.6, 6.2), "V": (0, 4.2, 140.0, 5.9),
}

LOGGER = logging.getLogger("score_fitness_mutations")


def setup_logging():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        handlers=[logging.FileHandler(OUT_DIR / "score_fitness_mutations.log"),
                  logging.StreamHandler(sys.stdout)],
    )


def reference_rbd() -> str:
    with open(paths.data_dir() / "prepared/full_seqid_aligned/rbd_train.drop56.tsv") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row["sequence_id"] == "EPI_ISL_402124":
                return row["sequence"].strip().upper()
    raise SystemExit("reference RBD not found")


def site_priors() -> dict[int, dict]:
    """Per-position escape priors from the LY-CoV1404 DMS v2 file."""
    out = {}
    with open(ESCAPE_CSV) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                pos = int(float(row.get("position", "")))
            except (TypeError, ValueError):
                continue
            d = out.setdefault(pos, {"is_key_escape_site": 0, "site_total_escape": 0.0, "site_max_escape": 0.0})
            d["is_key_escape_site"] = max(d["is_key_escape_site"],
                                          int(str(row.get("is_key_escape_site", "0")).strip().lower() in {"1", "true", "yes"}))
            try:
                d["site_total_escape"] = max(d["site_total_escape"], float(row.get("site_total_escape", 0) or 0))
            except ValueError:
                pass
            try:
                d["site_max_escape"] = max(d["site_max_escape"], float(row.get("site_max_escape", 0) or 0))
            except ValueError:
                pass
    return out


def label_stats_from_train() -> dict[str, tuple[float, float]]:
    df = pd.read_csv(paths.data_dir() / "prepared/dms_v3/dms_v3_train.tsv", sep="\t",
                     usecols=["assay_name", "score_raw"], dtype=str)
    out = {}
    for assay, g in df.groupby("assay_name"):
        vals = pd.to_numeric(g["score_raw"], errors="coerce").dropna()
        out[assay] = (float(vals.mean()), float(vals.std()))
    return out


def pick_assays(head_assays: dict, label_stats: dict) -> list[str]:
    picked = []
    for a in head_assays:
        low = a.lower()
        if any(k in low for k in ("binding", "expression", "escape")):
            picked.append(a)
    # order: binding, expression, escape
    order = [a for a in picked if "bind" in a.lower()] + \
            [a for a in picked if "express" in a.lower()] + \
            [a for a in picked if "escap" in a.lower()]
    order = list(dict.fromkeys(order))
    if not order:
        raise SystemExit(f"no binding/expression/escape assays in head bundle: {list(head_assays)}")
    return order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    setup_logging()

    muts = []
    with open(OUT_DIR / "train_era_mutations.tsv") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            muts.append(row)
    LOGGER.info("mutations to score: %d", len(muts))
    if not muts:
        raise SystemExit("no mutations — run prepare_fitness_frequencies.py first")
    ref = reference_rbd()
    priors = site_priors()
    LOGGER.info("escape site priors for %d positions", len(priors))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(BASE_MODEL)

    # --- PLLR features ---
    raw_model = load_mlm_model(BASE_MODEL).to(device).eval()
    dapt_model = maybe_load_adapter(load_mlm_model(BASE_MODEL), str(DAPT_ADAPTER),
                                    is_trainable=False).to(device).eval()
    if device == "cuda":
        raw_model, dapt_model = raw_model.to(torch.bfloat16), dapt_model.to(torch.bfloat16)

    for row in muts:
        pos = int(row["position"])
        wt, mut_aa = row["wt_aa"], row["mut_aa"]
        mut_seq = ref[: pos - 319] + mut_aa + ref[pos - 319 + 1:]
        spec = MutationSpec(wt_aa=wt, position_1based=pos - 319 + 1, mut_aa=mut_aa)
        row["sequence"] = mut_seq
        row["raw_esm_pllr"] = score_single_mutation_pllr(raw_model, tokenizer, mut_seq, spec, device)
        row["dapt_pllr"] = score_single_mutation_pllr(dapt_model, tokenizer, mut_seq, spec, device)
    LOGGER.info("PLLR features computed")

    # --- v3 inference ---
    cfg = load_config(COVEVO_CONFIG)
    head_bundle = torch.load(resolve_head_path(COVEVO_MODEL_DIR, HEAD_COVEVO), map_location="cpu", weights_only=False)
    head_assays = head_bundle["assays"]
    head_targets = head_bundle["targets"]
    feature_columns = list(head_bundle["feature_columns"])
    fstats = head_bundle["feature_stats"]
    max_length = int(cfg["dms"]["max_length"])
    label_stats = label_stats_from_train()
    assays = pick_assays(head_assays, label_stats)
    target_name = "Wuhan_Hu_1" if "Wuhan_Hu_1" in head_targets else sorted(head_targets)[0]
    target_id = head_targets[target_name]
    LOGGER.info("assays=%s target=%s", assays, target_name)

    rows = []
    for row in muts:
        pos = int(row["position"])
        wt, mut_aa = row["wt_aa"], row["mut_aa"]
        a, b = AA[wt], AA[mut_aa]
        pri = priors.get(pos, {"is_key_escape_site": 0, "site_total_escape": 0.0, "site_max_escape": 0.0})
        base = {
            "wt_sequence": ref, "sequence": row["sequence"],
            "mutation": f"{wt}{pos}{mut_aa}", "position": pos, "wt_aa": wt, "mut_aa": mut_aa,
            "local_position_0based": pos - 319,
            "raw_esm_pllr": row["raw_esm_pllr"], "dapt_pllr": row["dapt_pllr"],
            "delta_pllr_dapt_minus_raw": float(row["dapt_pllr"]) - float(row["raw_esm_pllr"]),
            "delta_charge": b[0] - a[0], "delta_hydrophobicity": b[1] - a[1],
            "delta_volume": b[2] - a[2], "delta_polarity": b[3] - a[3],
            "is_to_proline": int(mut_aa == "P"), "is_to_glycine": int(mut_aa == "G"),
            "is_to_cysteine": int(mut_aa == "C"), "is_rbm": int(438 <= pos <= 506),
            "is_key_escape_site": pri["is_key_escape_site"],
            "site_total_escape": pri["site_total_escape"], "site_max_escape": pri["site_max_escape"],
            "label": 0.0, "top_label": 0.0,
        }
        for assay in assays:
            rows.append({**base, "assay_name": assay, "assay_id": head_assays[assay], "target_id": target_id})

    dataset = PairedDmsDataset(rows, tokenizer, max_length, feature_columns, fstats)
    collator = PairedDmsCollator(tokenizer)
    model = CoVEvoEncoder(
        load_mlm_model(BASE_MODEL), len(head_assays), len(head_targets), len(feature_columns) * 2, cfg["covevo"]
    )
    model.heads.load_state_dict(head_bundle["heads"])
    model.assay_embedding.load_state_dict(head_bundle["assay_embedding"])
    model.target_embedding.load_state_dict(head_bundle["target_embedding"])
    model = model.to(device).eval()

    pred_norm = []
    with torch.no_grad():
        for start in range(0, len(dataset), args.batch_size):
            end = min(start + args.batch_size, len(dataset))
            batch = collator([dataset[i] for i in range(start, end)])
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                wt_input_ids=batch["wt_input_ids"], mut_input_ids=batch["mut_input_ids"],
                wt_attention_mask=batch["wt_attention_mask"], mut_attention_mask=batch["mut_attention_mask"],
                mutation_token_idx=batch["mutation_token_idx"],
                external_features=batch["external_features"],
                assay_id=batch["assay_id"], target_id=batch["target_id"],
            )
            pred_norm.extend(out["logits"].detach().cpu().tolist())

    id_to_assay = [None] * len(head_assays)
    for a, i in head_assays.items():
        id_to_assay[int(i)] = a
    with open(OUT_DIR / "mutation_scores.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["mutation", "position", "wt_aa", "mut_aa", "assay_name",
                    "pred_raw", "raw_esm_pllr", "dapt_pllr"])
        for row, pn in zip(rows, pred_norm):
            assay = id_to_assay[int(row["assay_id"])]
            mean, std = label_stats.get(assay, (0.0, 1.0))
            pred_raw = float(pn) * std + mean
            w.writerow([row["mutation"], row["position"], row["wt_aa"], row["mut_aa"],
                        assay, f"{pred_raw:.6f}", f"{row['raw_esm_pllr']:.6f}", f"{row['dapt_pllr']:.6f}"])
    LOGGER.info("saved mutation_scores.tsv: %d rows", len(rows))


if __name__ == "__main__":
    main()
