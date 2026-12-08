#!/usr/bin/env python
"""G18 — feature attribution for the single-antibody Stage C escape model.

Two deliverables:
  1. Integrated Gradients over the 15 external features (z's feature block) for
     every LY-CoV1404 escape test row -> mean |attribution| per feature.
  2. Ablation: zero each top feature (set to its standardized mean) -> change in
     within-target escape Spearman per background (BA.1/BA.2/Wuhan).

The backbone is evaluated once per sample (z cached); IG and ablation only pass
through the per-assay head (cheap). Model = $COVEVOAGENT_OUTPUT/dms_sft/dms_sft_v4_stageC
(best ckpt-1700, 15 feature columns incl. epitope_distance).

Outputs -> output/g18_attribution/{g18_attribution.json, g18_feature_attribution.png}
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from covevoagent import paths

ROOT = paths.repo_root()
from covevoagent.training import eval_covevo_escape as ev  # noqa: E402
from covevoagent.models.covevo_escape import CoVEvoEscapeEncoder  # noqa: E402
from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir, resolve_head_path, HEAD_COVEVO,
)
from covevoagent.models.train_utils import deep_update, set_global_seed  # noqa: E402
from covevoagent.config_loader import load_config

OUT = paths.output_dir() / "g18_attribution"
MODEL_DIR = paths.output_dir() / "dms_sft/dms_sft_v4_stageC"
CONFIG = ROOT / "src/covevoagent/training/configs/covevo_escape_stageC.yaml"
IG_STEPS = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = deep_update(load_config(CONFIG), {"covevo": {"return_attention": True}})
    set_global_seed(42)
    cfg["covevo"]["return_attention"] = True  # gate the z output

    tokenizer = load_tokenizer(cfg["model"]["model_name_or_path"])
    model_dir = MODEL_DIR
    head_bundle = torch.load(resolve_head_path(model_dir, HEAD_COVEVO), map_location="cpu", weights_only=False)
    rows, datasets, assays, label_stats, targets, cols, fstats = ev.build_rows_and_datasets(
        cfg, tokenizer, head_bundle)
    print("datasets built:", {k: len(v) for k, v in datasets.items()},
          "| features:", len(cols), cols)

    backbone = maybe_load_adapter(
        load_mlm_model(cfg["model"]["model_name_or_path"]),
        str(model_dir / "best_adapter"), is_trainable=False)
    model = CoVEvoEscapeEncoder(backbone, len(assays), len(targets), len(cols) * 2, cfg["covevo"])
    model.heads.load_state_dict(head_bundle["heads"])
    model.assay_embedding.load_state_dict(head_bundle["assay_embedding"])
    model.target_embedding.load_state_dict(head_bundle["target_embedding"])
    model.to(DEVICE).eval()

    escape_id = assays["LY_CoV1404_escape"]  # assays is already name -> id
    ds = datasets["test"]
    n_paths = 11  # 8-way fusion + 3 interface paths (stage C single-antibody)
    f_dim = len(cols) * 2
    f0 = n_paths * int(backbone.config.hidden_size)

    # ---- collect z + inputs for escape test rows ----
    zs, xs, aids, tars, labs, muts, poss = [], [], [], [], [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            r = ds.rows[i]
            if r["assay_name"] != "LY_CoV1404_escape":
                continue
            x = ds[i]
            batch = {k: torch.tensor([v]) if not torch.is_tensor(v) else v[None]
                     for k, v in x.items()
                     if k in ("wt_input_ids", "wt_attention_mask", "mut_input_ids",
                              "mut_attention_mask", "ab_input_ids", "ab_attention_mask",
                              "mutation_token_idx", "external_features", "assay_id", "target_id")}
            for k in ("mutation_token_idx", "assay_id", "target_id"):
                batch[k] = batch[k].to(DEVICE)
            for k in list(batch):
                if k.endswith("_input_ids") or k.endswith("_mask"):
                    batch[k] = batch[k].to(DEVICE)
            batch["external_features"] = batch["external_features"].float().to(DEVICE)
            out = model(labels=None, top_label=None, epitope_label=None, **batch)
            zs.append(out["z"][0].detach().cpu().numpy())
            xs.append(x["external_features"][:len(cols)])  # value half (mask half redundant)
            aids.append(int(x["assay_id"]))
            tars.append(r["target"])
            labs.append(float(r["score_raw"]))
            muts.append(r["mutation"]); poss.append(int(r["position"]))
    zs = np.stack(zs); xs = np.array(xs, dtype=np.float32)
    print(f"escape test rows cached: {len(zs)} | z dim {zs.shape[1]} | feature block {f0}:{f0+f_dim}")

    # ---- 1) Integrated Gradients over the feature block ----
    ig = np.zeros((len(zs), len(cols)), dtype=np.float64)
    head = model.heads[escape_id]
    for i in range(len(zs)):
        x = xs[i]
        z = torch.tensor(zs[i], dtype=torch.float32, device=DEVICE, requires_grad=False)
        path = torch.linspace(0, 1, IG_STEPS, device=DEVICE)[:, None] * torch.tensor(
            x, dtype=torch.float32, device=DEVICE)[None]
        grads = []
        for t in range(IG_STEPS):
            zt = z.clone()
            zt[f0:f0 + f_dim] = torch.cat([path[t], torch.ones(len(cols), device=DEVICE)])
            zt.requires_grad_(True)
            reg = head(zt)[0]
            g = torch.autograd.grad(reg, zt)[0][f0:f0 + len(cols)]
            grads.append(g.detach().cpu().numpy())
        ig[i] = x * np.mean(grads, axis=0)
    attr = np.abs(ig).mean(axis=0)
    attr_rank = sorted(zip(cols, attr.tolist()), key=lambda kv: -kv[1])
    print("\nmean |IG| per feature (escape output, test rows):")
    for name, a in attr_rank:
        print(f"  {name:24s} {a:.4f}")

    # ---- 2) ablation: zero one feature -> within-target Spearman delta ----
    def preds_with(feat_idx_zeroed=None):
        out = []
        for i in range(len(zs)):
            xf = np.concatenate([xs[i], np.ones(len(cols))]).astype(np.float32)
            if feat_idx_zeroed is not None:
                xf[feat_idx_zeroed] = 0.0
            z = torch.tensor(zs[i], dtype=torch.float32, device=DEVICE)
            z[f0:f0 + f_dim] = torch.tensor(xf, device=DEVICE)
            with torch.no_grad():
                out.append(head(z)[0].item())
        return np.array(out)

    base_preds = preds_with(None)
    tars_arr = np.array(tars)
    def within_target_sp(p):
        res = {}
        for t in sorted(set(tars)):
            m = tars_arr == t
            res[t] = spearman(p[m], np.array(labs)[m])
        res["mean"] = float(np.mean(list(res.values())))
        return res

    base_sp = within_target_sp(base_preds)
    print("\nbase within-target escape Spearman:", {k: round(v, 3) for k, v in base_sp.items()})
    ablation = {}
    top_feats = [name for name, _ in attr_rank[:6]]
    for name in top_feats:
        idx = cols.index(name)
        p = preds_with(idx)
        sp = within_target_sp(p)
        ablation[name] = {"spearman": {k: round(v, 4) for k, v in sp.items()},
                          "delta_mean": round(sp["mean"] - base_sp["mean"], 4)}
        print(f"  zero {name:24s} -> mean {sp['mean']:.3f} (Δ {sp['mean']-base_sp['mean']:+.3f})")

    results = {
        "model": "covevo_escape_stageC (best)", "n_escape_test": len(zs),
        "feature_columns": cols, "mean_abs_ig": {k: round(v, 5) for k, v in attr_rank},
        "base_within_target_spearman": {k: round(v, 4) for k, v in base_sp.items()},
        "ablation_top_features": ablation,
    }
    (OUT / "g18_attribution.json").write_text(json.dumps(results, indent=1))

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    names = [n for n, _ in attr_rank][::-1]
    vals = [v for _, v in attr_rank][::-1]
    ax[0].barh(names, vals, color="#2b6cb0")
    ax[0].set_title("G18: mean |IG| per feature (escape output, Stage C)")
    ax[0].set_xlabel("mean |attribution|")
    deltas = [ablation[n]["delta_mean"] for n in top_feats]
    ax[1].barh(top_feats, deltas, color="#c53030")
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_title("Ablation: Δ within-target escape Spearman (mean)")
    ax[1].set_xlabel("Δ Spearman (zeroing the feature)")
    fig.tight_layout()
    fig.savefig(OUT / "g18_feature_attribution.png", dpi=150)
    print("\nwrote ->", OUT)


if __name__ == "__main__":
    main()
