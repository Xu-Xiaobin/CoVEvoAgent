#!/usr/bin/env python
"""R1d (ACP): incremental feature-group ablation for v3 by zeroing feature groups at
inference time (reviewer point 1). Reuses the official independent-eval pipeline and
only hooks the external_features tensor."""
import argparse, json, logging, sys
from pathlib import Path

import torch


from covevoagent.training import eval_dms_sft_v3 as ev  # noqa: E402
from covevoagent.models.model import resolve_head_path, HEAD_V3

PRIOR_COLS = {"is_key_escape_site", "site_total_escape", "site_max_escape"}
PLLR_COLS = {"dapt_pllr", "raw_esm_pllr", "delta_pllr_dapt_minus_raw"}
PHYSCHEM_COLS = {"delta_charge", "delta_hydrophobicity", "delta_volume", "delta_polarity"}

def evaluate_split_ablated(model, dataset, rows, tokenizer, assay_to_id, label_stats,
                           batch_size, device, feat_cols, zero_cols):
    collator = ev.PairedDmsCollator(tokenizer)
    id_to_assay = [None] * len(assay_to_id)
    for assay, idx in assay_to_id.items():
        id_to_assay[int(idx)] = assay
    zero_idx = {i for i, c in enumerate(feat_cols) if c in zero_cols}
    pred_norm, assay_ids = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            batch = collator([dataset[i] for i in range(start, end)])
            batch = {k: v.to(device) for k, v in batch.items()}
            ef = batch["external_features"]
            if zero_idx:
                ef = ef.clone()
                for j in zero_idx:
                    ef[:, j] = 0.0
                ef[:, [j + len(feat_cols) for j in zero_idx]] = 0.0  # delta half too
            outputs = model(
                wt_input_ids=batch["wt_input_ids"], mut_input_ids=batch["mut_input_ids"],
                wt_attention_mask=batch["wt_attention_mask"], mut_attention_mask=batch["mut_attention_mask"],
                mutation_token_idx=batch["mutation_token_idx"], external_features=ef,
                assay_id=batch["assay_id"], target_id=batch["target_id"],
                labels=None, top_label=None,
            )
            pred_norm.extend(outputs["logits"].detach().cpu().tolist())
            assay_ids.extend(batch["assay_id"].detach().cpu().tolist())
    pred_raw = ev.inverse_transform(pred_norm, assay_ids, id_to_assay, label_stats)
    y_true = [float(row["score_raw"]) for row in rows]
    return pred_raw, ev.add_error_metrics(ev.summarize_regression_metrics(y_true, pred_raw), y_true, pred_raw), \
        ev.grouped_metrics(rows, pred_raw, lambda r: f"{r['assay_name']}|{r['target']}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--groups", default="all,no_priors,priors_only,sequence_only,no_pllr,no_physchem")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--override", nargs="*", default=None)
    args = ap.parse_args()

    cfg = ev.deep_update(ev.load_yaml(args.config), ev.parse_kv_overrides(args.override))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = ev.load_tokenizer(cfg["model"]["model_name_or_path"])
    model_dir = Path(args.model_dir)
    head_bundle = torch.load(resolve_head_path(model_dir, HEAD_V3), map_location="cpu", weights_only=False)
    rows, datasets, assays, label_stats, targets, cols, fstats = ev.build_rows_and_datasets(cfg, tokenizer, head_bundle)
    backbone = ev.maybe_load_adapter(ev.load_mlm_model(cfg["model"]["model_name_or_path"]),
                                     str(model_dir / "best_adapter"), is_trainable=False)
    model = ev.MutationEffectEncoder(backbone, len(assays), len(targets), len(cols) * 2, cfg["v3"])
    model.heads.load_state_dict(head_bundle["heads"])
    model.assay_embedding.load_state_dict(head_bundle["assay_embedding"])
    model.target_embedding.load_state_dict(head_bundle["target_embedding"])
    model.to(device)

    zero_map = {
        "all": set(),
        "no_priors": PRIOR_COLS,
        "priors_only": {c for c in cols if c not in PRIOR_COLS},
        "sequence_only": set(cols),
        "no_pllr": PLLR_COLS,
        "no_physchem": PHYSCHEM_COLS,
    }
    results = {}
    for g in args.groups.split(","):
        if g not in zero_map:
            raise SystemExit(f"unknown group {g}")
        preds, overall, per = evaluate_split_ablated(model, datasets["test"], rows["test"], tokenizer,
                                                     assays, label_stats, args.batch_size, device,
                                                     cols, zero_map[g])
        results[g] = {"overall_spearman": round(overall["spearman"], 4),
                      "within_target": {k: round(v["spearman"], 4) for k, v in per.items()}}
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    ev.save_json({"feature_columns": cols, "zero_map": {k: sorted(v) for k, v in zero_map.items()},
                  "results": results}, str(out / "r1d_feature_ablation.json"))
    print(json.dumps(results, indent=1))

if __name__ == "__main__":
    main()
