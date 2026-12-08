#!/usr/bin/env python
"""G45 R6' — v3 SFT heads on the sarbecovirus backbones (declared secondary arm).

Frozen design: report/plan_g45_r5_sarbecovirus_radius.md section 4 (EN and ZH),
written before this script was run.
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from covevoagent.config_loader import load_config
from covevoagent import paths

ROOT = paths.repo_root()
MODEL_DIR = paths.output_dir() / "dms_sft/dms_sft_v3_r1c_noprior"
CFG = ROOT / "src/covevoagent/training/configs/covevo_primary.yaml"
R5 = paths.output_dir() / "g46_r5_sarbeco/r5_sarbeco.tsv"
SCORED = paths.output_dir() / "g46_r5_sarbeco/pllr_sarbeco.tsv"
OUT = paths.output_dir() / "g47_r6_covevo_heads"
BASE = str(paths.esm2_base_dir())
AA = {
    "A": (0, 1.8, 88.6, 8.1), "R": (1, -4.5, 173.4, 10.5), "N": (0, -3.5, 114.1, 11.6),
    "D": (-1, -3.5, 111.1, 13.0), "C": (0, 2.5, 108.5, 5.5), "Q": (0, -3.5, 143.8, 10.5),
    "E": (-1, -3.5, 138.4, 12.3), "G": (0, -0.4, 60.1, 9.0), "H": (0.1, -3.2, 153.2, 10.4),
    "I": (0, 4.5, 166.7, 5.2), "L": (0, 3.8, 166.7, 4.9), "K": (1, -3.9, 168.6, 11.3),
    "M": (0, 1.9, 162.9, 5.7), "F": (0, 2.8, 189.9, 5.2), "P": (0, -1.6, 112.7, 8.0),
    "S": (0, -0.8, 89.0, 9.2), "T": (0, -0.7, 116.1, 8.6), "W": (0, -0.9, 227.8, 5.4),
    "Y": (0, -1.3, 193.6, 6.2), "V": (0, 4.2, 140.0, 5.9),
}


ALIAS = {"SARS-CoV-2": "SARS-CoV-2_MN908947", "RaTG13": "RaTG13_MN996532",
         "GD-Pangolin": "Pangolin_GD-consensus_Lam2020",
         "SARS-CoV-1_Urbani_HP03L": "SARS-CoV-1_Urbani_HP03L_AY278741",
         "SARS-CoV-1_PC4-137_PC04": "SARS-CoV-1_PC4-137_PC04_AY627045",
         "BM48-31": "BM48-31_NC014470", "BtKY72": "BtKY72_KY352407",
         "Rs7327": "Rs7327_KY417151"}


def readfa(p):
    seqs, name, buf = {}, None, []
    for line in open(p):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(buf)
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def block_boot(pos, x, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(pos)
    by = defaultdict(list)
    for i, p in enumerate(pos):
        by[p].append(i)
    v = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = [i for p in pick for i in by[p]]
        v.append(spearman(x[ii], y[ii]))
    v = np.array([t for t in v if np.isfinite(t)])
    return (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4),
            round(float((v <= 0).mean()), 4)) if len(v) else (None, None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    import sys
    from covevoagent.models.covevo import CoVEvoEncoder, PairedDmsCollator, PairedDmsDataset
    from covevoagent.models.model import load_tokenizer, load_mlm_model, maybe_load_adapter, resolve_head_path, HEAD_COVEVO

    bundle = torch.load(resolve_head_path(MODEL_DIR, HEAD_COVEVO), map_location="cpu", weights_only=False)
    cols = bundle["feature_columns"]
    fstats = bundle["feature_stats"]
    assays, targets = bundle["assays"], bundle["targets"]
    covevocfg = load_config(CFG)["covevo"]

    # --- offset: exact match of the SARS-CoV-2 alignment row inside the Wuhan 223-aa window
    wuhan_window = None
    for r in csv.DictReader(open(paths.data_dir() / "prepared/dms_v3/dms_v3_train.tsv"), delimiter="\t"):
        if r["target"] == "Wuhan_Hu_1":
            wuhan_window = r["augmented_wt_sequence"]
            break
    assert wuhan_window and len(wuhan_window) == 223, (wuhan_window and len(wuhan_window))
    aln = readfa(paths.data_dir() / "benchmark/sarbecovirus/homolog_RBD_aa_aligned.fasta")
    sars2_row = aln["SARS-CoV-2_MN908947"].replace("-", "")
    offset = wuhan_window.find(sars2_row)
    print(f"[r6] Wuhan window len={len(wuhan_window)}; SARS-CoV-2 alignment row len={len(sars2_row)}; "
          f"exact-match offset={offset}", flush=True)
    assert offset >= 0, "alignment row not found in the Wuhan window"

    # --- backbones -> 223-ish windows (contiguous insertion, declared)
    rows = list(csv.DictReader(open(R5), delimiter="\t"))
    scored = {}
    for r in csv.DictReader(open(SCORED), delimiter="\t"):
        scored[(r["backbone_id"], int(r["position"]), r["mut_aa"])] = (float(r["pllr_raw"]), float(r["pllr_dapt"]))
    back_seqs = {b: aln[v].replace("-", "") for b, v in ALIAS.items()}
    anc = readfa(paths.data_dir() / "benchmark/sarbecovirus/asr_ancestors_unique.fasta")
    back_seqs.update({k: v.replace("-", "") for k, v in anc.items()})
    windows = {}
    for b in sorted({r["backbone_id"] for r in rows}):
        s = back_seqs[b]
        windows[b] = wuhan_window[:offset] + s + wuhan_window[offset + len(sars2_row):]

    # --- build dataset rows
    ds_rows = []
    for r in rows:
        b, pos, wt, mut = r["backbone_id"], int(r["position"]), r["wt_aa"], r["mut_aa"]
        w = windows[b]
        widx = offset + (pos - 1)                      # 0-based index in the window
        if w[widx] != wt:
            continue
        raw_p, dapt_p = scored[(b, pos, mut)]
        a, bb = AA[wt], AA[mut]
        feats = {
            "raw_esm_pllr": raw_p, "dapt_pllr": dapt_p,
            "delta_pllr_dapt_minus_raw": dapt_p - raw_p,
            "delta_charge": bb[0] - a[0], "delta_hydrophobicity": bb[1] - a[1],
            "delta_volume": bb[2] - a[2], "delta_polarity": bb[3] - a[3],
            "is_to_proline": int(mut == "P"), "is_to_glycine": int(mut == "G"),
            "is_to_cysteine": int(mut == "C"),
            "is_rbm": int(438 <= int(r["sars2_position"]) <= 506),
            "is_key_escape_site": 0, "site_total_escape": 0.0, "site_max_escape": 0.0,
        }
        ds_rows.append({"wt_sequence": w, "sequence": w[:widx] + mut + w[widx + 1:],
                        "local_position_0based": widx, "backbone_id": b, "position": pos,
                        "wt_aa": wt, "mut_aa": mut, "pct_id_sars2": float(r["pct_id_sars2"]),
                        "huACE2": r["huACE2"], "expression": r["expression"],
                        "pllr_raw": raw_p, "pllr_dapt": dapt_p, "label": 0.0, "top_label": 0.0,
                        **{k: feats.get(k, "") for k in cols}})
    print(f"[r6] rows built={len(ds_rows)} (of {len(rows)})", flush=True)
    if args.limit:
        ds_rows = ds_rows[: args.limit]

    tok = load_tokenizer(BASE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = maybe_load_adapter(load_mlm_model(BASE), str(MODEL_DIR / "best_adapter"),
                                  is_trainable=False)
    model = CoVEvoEncoder(backbone, len(assays), len(targets), len(cols) * 2, covevocfg)
    model.heads.load_state_dict(bundle["heads"])
    model.assay_embedding.load_state_dict(bundle["assay_embedding"])
    model.target_embedding.load_state_dict(bundle["target_embedding"])
    model = model.to(device).eval()   # float32, as in eval_dms_sft_v3_independent.py
    coll = PairedDmsCollator(tok)

    preds = {a: [] for a in ("ACE2_binding", "RBD_expression")}
    for assay in preds:
        ds = PairedDmsDataset([{**r, "assay_id": assays[assay], "target_id": targets["Wuhan_Hu_1"]}
                               for r in ds_rows], tok, 225, cols, fstats)
        out = []
        for s in range(0, len(ds), args.batch):
            batch = coll([ds[i] for i in range(s, min(s + args.batch, len(ds)))])
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.no_grad():
                res = model(wt_input_ids=batch["wt_input_ids"], mut_input_ids=batch["mut_input_ids"],
                            wt_attention_mask=batch["wt_attention_mask"],
                            mut_attention_mask=batch["mut_attention_mask"],
                            mutation_token_idx=batch["mutation_token_idx"],
                            external_features=batch["external_features"],
                            assay_id=batch["assay_id"], target_id=batch["target_id"])
            out.extend(res["logits"].detach().float().cpu().tolist())
        preds[assay] = out
        print(f"[r6] {assay}: {len(out)} predictions", flush=True)

    # --- write per-row predictions + per-backbone analysis
    outp = OUT / "r6_v3_predictions.tsv"
    with open(outp, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["backbone_id", "position", "mut_aa", "pct_id_sars2", "huACE2", "expression",
                    "pllr_raw", "pllr_dapt", "pred_ACE2_binding", "pred_RBD_expression"])
        for i, r in enumerate(ds_rows):
            w.writerow([r["backbone_id"], r["position"], r["mut_aa"], r["pct_id_sars2"],
                        r["huACE2"], r["expression"], r["pllr_raw"], r["pllr_dapt"],
                        preds["ACE2_binding"][i], preds["RBD_expression"][i]])
    by = defaultdict(list)
    for i, r in enumerate(ds_rows):
        by[r["backbone_id"]].append(i)
    res = {}
    print(f"{'backbone':26s} {'id%':>5s} {'n':>4s} | {'v3 bind':>8s} {'CI95':>18s} {'daptPLR':>8s} | {'v3 expr':>8s} {'exprPLR':>8s}")
    for b, ii in sorted(by.items(), key=lambda kv: -ds_rows[kv[1][0]]["pct_id_sars2"]):
        y = [float(ds_rows[i]["huACE2"]) for i in ii if ds_rows[i]["huACE2"] not in ("", "NA")]
        ii_ok = [i for i in ii if ds_rows[i]["huACE2"] not in ("", "NA")]
        pos = np.array([int(ds_rows[i]["position"]) for i in ii_ok])
        yv = np.array([float(ds_rows[i]["huACE2"]) for i in ii_ok])
        v3b = np.array([preds["ACE2_binding"][i] for i in ii_ok])
        dapt = np.array([float(ds_rows[i]["pllr_dapt"]) for i in ii_ok])
        e_ok = [i for i in ii if ds_rows[i]["expression"] not in ("", "NA")]
        yex = np.array([float(ds_rows[i]["expression"]) for i in e_ok]) if e_ok else np.array([])
        v3e = np.array([preds["RBD_expression"][i] for i in e_ok]) if e_ok else np.array([])
        eplr = np.array([float(ds_rows[i]["pllr_dapt"]) for i in e_ok]) if e_ok else np.array([])
        rho = spearman(v3b, yv); lo, hi, ple0 = block_boot(pos, v3b, yv)
        entry = {"pct_id_sars2": ds_rows[ii[0]]["pct_id_sars2"], "n": len(ii_ok),
                 "n_positions": int(len(set(pos))),
                 "v3_binding_rho": None if not np.isfinite(rho) else round(rho, 4),
                 "v3_binding_ci": [lo, hi], "v3_binding_p_le0": ple0,
                 "dapt_pllr_rho": round(spearman(dapt, yv), 4),
                 "paired_delta_v3_minus_dapt": round(rho - spearman(dapt, yv), 4),
                 "v3_expression_rho": (round(spearman(v3e, yex), 4) if len(yex) > 20 else None),
                 "dapt_pllr_expression_rho": (round(spearman(eplr, yex), 4) if len(yex) > 20 else None)}
        res[b] = entry
        print(f"{b:26s} {entry['pct_id_sars2']:5.1f} {entry['n']:4d} | {entry['v3_binding_rho']:+8.4f} "
              f"[{lo:+.3f},{hi:+.3f}] {entry['dapt_pllr_rho']:+8.4f} | "
              f"{str(entry['v3_expression_rho']):>8s} {str(entry['dapt_pllr_expression_rho']):>8s}")
    (OUT / "r6_v3heads_analysis.json").write_text(json.dumps(
        {"model_dir": str(MODEL_DIR), "offset": offset, "wuhan_window_len": len(wuhan_window),
         "n_rows": len(ds_rows), "assays": ["ACE2_binding", "RBD_expression"],
         "target_placeholder": "Wuhan_Hu_1", "window_lengths": {b: len(w) for b, w in windows.items()},
         "per_backbone": res}, indent=1))
    print(f"\n[r6] artifacts -> {OUT}")


if __name__ == "__main__":
    main()
