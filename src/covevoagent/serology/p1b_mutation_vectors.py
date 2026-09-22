#!/usr/bin/env python
"""G23 P1b — mutation-vector projection: forecast test-era variant positions.

Uses the official Step 8 MAFFT alignment (native coords offset by real
deletions in some haplotypes), so all embeddings live in one coordinate
system (reference RBD 319-541):

  1. WT RBD from REF_WUHAN_HU_1 aligned columns (223 aa, "RVQP...").
  2. Test-era variant representatives (XBB.1.5, JN.1, KP.3, XEC, LP.8.1,
     NB.1.8.1, XFG) = largest-sample-count haplotype per lineage prefix.
  3. Per-mutation embeddings: WT with each point mutation applied ->
     delta = emb(mutant) - emb(WT).  (DAPT and raw ESM2.)
  4. Forecast: pred_emb(V) = emb(WT) + sum(deltas); PCA basis fit on
     train+time_val haplotypes only (no test leakage).
  5. Validation: predicted vs actual PCA position per variant (2D and 5D);
     zero-model (random same-size mutation subsets from the real pool);
     error vs mutation-count correlation.

Outputs -> output/antigenic_cartography_v2/g23_p1b_mutation_vectors.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.build_antigenic_map import (  # noqa: E402
    parse_fasta, load_haplotype_metadata, epoch_of,
    load_tokenizer, load_mlm_model, maybe_load_adapter, embed_rbds, DAPT_ADAPTER,
)

ALN = Path((str(paths.cache_dir() / "data_processing") + '/step8_phylogeny/step8_spike_haplotypes_aligned.fasta'))
OUT = ROOT / "output/antigenic_cartography_v2"
TARGETS = ["XBB.1.5", "JN.1", "KP.3", "XEC", "LP.8.1", "NB.1.8.1", "XFG"]
RBD_START, RBD_END = 319, 541
ZERO_MODEL_REPS = 30
PCA_DIMS = [2, 5]
RESULTS = {}


def get_alignment():
    aln = parse_fasta(ALN)
    ref = aln["REF_WUHAN_HU_1"]
    nongap = [i for i, c in enumerate(ref) if c != "-"]
    # reference non-gap columns for native positions 319..541 (223 cols)
    rbd_cols = nongap[RBD_START - 1 : RBD_END]
    wt_rbd = "".join(ref[i] for i in rbd_cols)
    return aln, rbd_cols, wt_rbd


def extract_mutations(aln, rbd_cols, wt_rbd):
    """Point mutations per target variant relative to WT (aligned coordinates)."""
    meta = load_haplotype_metadata()
    out = {}
    for t in TARGETS:
        cands = []
        for hid in aln:
            if hid == "REF_WUHAN_HU_1":
                continue
            ln = meta.get(hid, {}).get("dominant_lineage", "")
            if ln == t or ln.startswith(t + "."):
                cands.append((meta.get(hid, {}).get("sample_count", 0), hid))
        if not cands:
            print(f"  [skip] {t}: no haplotypes")
            continue
        cands.sort(reverse=True)
        _, top_hid = cands[0]
        seq = aln[top_hid]
        muts = []
        dels = 0
        for col in rbd_cols:
            ra, va = aln["REF_WUHAN_HU_1"][col], seq[col]
            if va == "-":
                dels += 1
                continue
            if ra != va:
                native_pos = RBD_START + (rbd_cols.index(col))
                muts.append({"pos": native_pos, "wt": ra, "mut": va})
        out[t] = {"top_hid": top_hid, "n_haplotypes": len(cands),
                  "n_samples": cands[0][0], "mutations": muts, "deletions": dels}
        print(f"  {t}: top={top_hid} n_hap={len(cands)} n_muts={len(muts)} dels={dels}")
    return out


def embed_model(adapter_path, model_tag):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(str(Path(str(paths.esm2_base_dir()))))
    base = load_mlm_model(str(Path(str(paths.esm2_base_dir()))))
    model = maybe_load_adapter(base, adapter_path, is_trainable=False).to(device).eval()
    if device == "cuda":
        model = model.to(torch.bfloat16)
    print(f"  model ready: {model_tag}")
    return model, tokenizer, device


def run_model(model_tag, adapter_path, aln, rbd_cols, wt_rbd, variants):
    t0 = time.time()
    model, tokenizer, device = embed_model(adapter_path, model_tag)
    out = {}

    # 1) WT + per-mutation sequences (WT coordinate frame)
    wt_seq = wt_rbd
    mut_pool = sorted({(m["pos"], m["wt"], m["mut"]) for v in variants.values() for m in v["mutations"]})
    seqs = [wt_seq] + [
        wt_seq[: (p - RBD_START)] + m + wt_seq[(p - RBD_START) + 1:] for (p, w, m) in mut_pool
    ]
    emb = embed_rbds(model, tokenizer, seqs, batch_size=64, device=device)[0]
    emb_wt = emb[0]
    delta = {mut: emb[i + 1] - emb_wt for i, mut in enumerate(mut_pool)}

    # 2) PCA basis: train+time_val haplotypes (aligned RBD, no test leakage)
    meta = load_haplotype_metadata()
    basis_seqs, basis_ids = [], []
    for hid in aln:
        if hid == "REF_WUHAN_HU_1":
            continue
        ep = epoch_of(meta.get(hid, {}).get("first_date", ""))
        if ep in ("train", "time_val"):
            basis_seqs.append("".join(aln[hid][c] for c in rbd_cols if aln[hid][c] != "-"))
            basis_ids.append(hid)
    Xb = embed_rbds(model, tokenizer, basis_seqs, batch_size=64, device=device)[0]
    Xb = Xb / np.linalg.norm(Xb, axis=1, keepdims=True)
    pca = PCA(n_components=max(PCA_DIMS), random_state=42)
    pca.fit(Xb)
    print(f"  PCA basis: {len(basis_ids)} haplotypes, var explained {pca.explained_variance_ratio_[:3]}")

    def project(vec):
        return pca.transform((vec / np.linalg.norm(vec)).reshape(1, -1))[0]

    # 3) per-variant forecast + actual
    variants_out = {}
    actual_pp = {}
    for t, v in variants.items():
        pred_vec = emb_wt.astype(np.float64).copy()
        for m in v["mutations"]:
            pred_vec += delta[(m["pos"], m["wt"], m["mut"])].astype(np.float64)
        # actual: aligned RBD embedding of the top haplotype
        top_hid = v["top_hid"]
        act_seq = "".join(c for c in (aln[top_hid][c] for c in rbd_cols) if c != "-")
        act_vec = embed_rbds(model, tokenizer, [act_seq], batch_size=1, device=device)[0][0]
        pred_p, act_p = project(pred_vec), project(act_vec)
        actual_pp[t] = act_p
        variants_out[t] = {
            **v,
            "pred_pos": {str(d): pred_p[:d].tolist() for d in PCA_DIMS},
            "actual_pos": {str(d): act_p[:d].tolist() for d in PCA_DIMS},
            "err": {str(d): float(np.linalg.norm(pred_p[:d] - act_p[:d])) for d in PCA_DIMS},
        }
        print(f"  {t}: err2d={variants_out[t]['err']['2']:.3f} err5d={variants_out[t]['err']['5']:.3f}")

    # 4) zero model: random mutation subsets (same size) from real pool
    zm = {str(d): [] for d in PCA_DIMS}
    rng = np.random.default_rng(42)
    pool_keys = list(delta.keys())
    for t, v in variants.items():
        k = len(v["mutations"])
        ap_vec = actual_pp[t]
        for _ in range(ZERO_MODEL_REPS):
            sub = rng.choice(len(pool_keys), size=k, replace=False)
            pred_vec = emb_wt.astype(np.float64).copy()
            for i in sub:
                pred_vec += delta[pool_keys[int(i)]].astype(np.float64)
            pp = project(pred_vec)
            for d in PCA_DIMS:
                zm[str(d)].append(float(np.linalg.norm(pp[:d] - ap_vec[:d])))
    out["zero_model"] = {d: {"mean": float(np.mean(vv)), "std": float(np.std(vv)), "pct5": float(np.percentile(vv, 5))} for d, vv in zm.items()}

    # 5) error vs mutation count
    errs = [variants_out[t]["err"]["2"] for t in variants_out]
    nms = [len(variants_out[t]["mutations"]) for t in variants_out]
    out["err_vs_nmuts_spearman"] = float(spearmanr(errs, nms)[0])
    out["variants"] = variants_out
    out["wall_sec"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    aln, rbd_cols, wt_rbd = get_alignment()
    print(f"alignment: {len(aln)} records; RBD cols {rbd_cols[0]}-{rbd_cols[-1]}; WT RBD len {len(wt_rbd)}")
    variants = extract_mutations(aln, rbd_cols, wt_rbd)
    print("--- DAPT ---")
    RESULTS["DAPT"] = run_model("DAPT", DAPT_ADAPTER, aln, rbd_cols, wt_rbd, variants)
    print("--- raw ESM2 ---")
    RESULTS["raw_ESM2"] = run_model("raw ESM2", None, aln, rbd_cols, wt_rbd, variants)
    with open(OUT / "g23_p1b_mutation_vectors.json", "w") as fh:
        json.dump(RESULTS, fh, indent=2)
    print("saved ->", OUT / "g23_p1b_mutation_vectors.json")
