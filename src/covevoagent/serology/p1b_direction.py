#!/usr/bin/env python
"""G23 P1b addendum — directional alignment of mutation-vector forecasts.

Complement to the position-error table: cosine alignment between predicted
and actual displacement vectors (relative to WT) and relative error, in the
full embedding space (not PCA projection).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.build_antigenic_map import (  # noqa: E402
    parse_fasta, load_tokenizer, load_mlm_model, maybe_load_adapter,
    embed_rbds, DAPT_ADAPTER,
)
from covevoagent.serology.p1b_mutation_vectors import get_alignment, extract_mutations  # noqa: E402

ALN = Path((str(paths.cache_dir() / "data_processing") + '/step8_phylogeny/step8_spike_haplotypes_aligned.fasta'))
OUT = ROOT / "output/antigenic_cartography_v2"


def displacement_stats(model_tag, adapter_path, aln, rbd_cols, wt_rbd, variants):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(str(Path(str(paths.esm2_base_dir()))))
    base = load_mlm_model(str(Path(str(paths.esm2_base_dir()))))
    model = maybe_load_adapter(base, adapter_path, is_trainable=False).to(device).eval()
    if device == "cuda":
        model = model.to(torch.bfloat16)

    wt_vec = embed_rbds(model, tokenizer, [wt_rbd], batch_size=1, device=device)[0][0].astype(np.float64)
    mut_pool = sorted({(m["pos"], m["wt"], m["mut"]) for v in variants.values() for m in v["mutations"]})
    seqs = [wt_rbd] + [wt_rbd[: (p - 319)] + m + wt_rbd[(p - 319) + 1:] for (p, w, m) in mut_pool]
    emb = embed_rbds(model, tokenizer, seqs, batch_size=64, device=device)[0]
    delta = {mut: emb[i + 1].astype(np.float64) - wt_vec for i, mut in enumerate(mut_pool)}

    rows = {}
    rng = np.random.default_rng(42)
    pool_keys = list(delta.keys())
    for t, v in variants.items():
        act_seq = "".join(c for c in (aln[v["top_hid"]][c] for c in rbd_cols) if c != "-")
        act_vec = embed_rbds(model, tokenizer, [act_seq], batch_size=1, device=device)[0][0].astype(np.float64)
        pred_vec = wt_vec.copy()
        for m in v["mutations"]:
            pred_vec += delta[(m["pos"], m["wt"], m["mut"])]
        a, p = act_vec - wt_vec, pred_vec - wt_vec
        na, np_ = np.linalg.norm(a), np.linalg.norm(p)
        cos = float(np.dot(a, p) / (na * np_ + 1e-12)) if na > 1e-9 and np_ > 1e-9 else float("nan")
        # zero-model cosine: random same-size mutation subsets
        zm_cos = []
        k = len(v["mutations"])
        for _ in range(30):
            sub = rng.choice(len(pool_keys), size=k, replace=False)
            pz = wt_vec.copy()
            for i in sub:
                pz += delta[pool_keys[int(i)]]
            z = pz - wt_vec
            nz = np.linalg.norm(z)
            zm_cos.append(float(np.dot(a, z) / (na * nz + 1e-12)) if na > 1e-9 and nz > 1e-9 else float("nan"))
        rows[t] = {
            "actual_disp_norm": float(na),
            "pred_disp_norm": float(np_),
            "cosine_align": cos,
            "zero_model_cos_mean": float(np.nanmean(zm_cos)),
            "zero_model_cos_std": float(np.nanstd(zm_cos)),
            "rel_err": float(np.linalg.norm(a - p) / (na + 1e-12)),
        }
        print(f"  {t}: |actual|={rows[t]['actual_disp_norm']:.4f} |pred|={rows[t]['pred_disp_norm']:.4f} "
              f"cos={cos:.3f} zm_cos={rows[t]['zero_model_cos_mean']:.3f}±{rows[t]['zero_model_cos_std']:.3f} "
              f"rel_err={rows[t]['rel_err']:.3f}")
    return rows


if __name__ == "__main__":
    aln, rbd_cols, wt_rbd = get_alignment()
    variants = extract_mutations(aln, rbd_cols, wt_rbd)
    res = {}
    print("--- DAPT ---")
    res["DAPT"] = displacement_stats("DAPT", DAPT_ADAPTER, aln, rbd_cols, wt_rbd, variants)
    print("--- raw ESM2 ---")
    res["raw_ESM2"] = displacement_stats("raw ESM2", None, aln, rbd_cols, wt_rbd, variants)
    with open(OUT / "g23_p1b_direction.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print("saved ->", OUT / "g23_p1b_direction.json")
