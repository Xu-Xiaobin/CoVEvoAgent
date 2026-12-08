#!/usr/bin/env python
"""G23 P3 — CLS-pooling comparison (free answer to the pooling question).

Re-runs the two quantitative validation pipelines with the CLS embedding
(haplotype_embeddings_cls.npy) instead of the mean-pool:
  1. Wilks 2023 titer validation (G12 protocol, 11 matched antigens)
  2. Grewar 2024 Table S1 validation (G23 P2 protocol)
and compares against the mean-pool numbers.

Outputs -> output/antigenic_cartography_v2/g23_p3_cls.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.build_antigenic_map import (  # noqa: E402
    TITER_LINEAGE_MAP, load_haplotype_metadata, load_titer_distances,
    l2_normalize, mantel_test,
)
from covevoagent.serology.p2_titers import (  # noqa: E402
    TABLE_S1, VARIANT_PREFIXES, D614G_REPRESENTATIVE, centroid_for,
)

OUT = ROOT / "output/antigenic_cartography_v2"


def wilks_validation(X, hap_ids, meta, label):
    """G12 protocol: titer distances vs embedding distances (11 matched antigens)."""
    antigens, titer_dist = load_titer_distances()
    matched = []
    for ag in antigens:
        prefix = TITER_LINEAGE_MAP.get(ag)
        if prefix is None:
            continue
        prefixes = (prefix,) if isinstance(prefix, str) else prefix
        idx = []
        for i, h in enumerate(hap_ids):
            ln = meta.get(h, {}).get("dominant_lineage", "")
            for p in prefixes:
                if ln == p or ln.startswith(p + "."):
                    idx.append(i)
                    break
        if len(idx) >= 5:
            matched.append((ag, idx))
    if len(matched) < 3:
        return None
    n = len(matched)
    emb = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            c1 = l2_normalize(X[matched[i][1]].mean(axis=0, keepdims=True))[0]
            c2 = l2_normalize(X[matched[j][1]].mean(axis=0, keepdims=True))[0]
            emb[i, j] = emb[j, i] = 1.0 - float(c1 @ c2)
    idx_m = [antigens.index(ag) for ag, _ in matched]
    rho, p, nv = mantel_test(titer_dist[np.ix_(idx_m, idx_m)], emb, n_perm=5000)
    print(f"  {label} Wilks: Spearman={rho:.4f} Mantel p={p:.4g} (n_pairs={nv})")
    return {"n_antigens": n, "spearman": float(rho), "mantel_p": float(p), "n_pairs": int(nv)}


def grewar_validation(X, hap_ids, meta, label):
    """G23 P2 protocol: Grewar Table S1 antigenic distance vs embedding distance to B.1."""
    b1, n_b1 = centroid_for(X, hap_ids, meta, D614G_REPRESENTATIVE)
    if b1 is None:
        return None
    d_h, d_m = [], []
    for var, (h_dist, m_dist) in TABLE_S1.items():
        c, n = centroid_for(X, hap_ids, meta, VARIANT_PREFIXES[var])
        if c is None:
            continue
        d_emb = 1.0 - float(c @ b1)
        if h_dist is not None:
            d_h.append((d_emb, h_dist))
        if m_dist is not None:
            d_m.append((d_emb, m_dist))
    res = {}
    for key, pairs in [("human_map", d_h), ("merged_map", d_m)]:
        if len(pairs) >= 5:
            x = np.array([p[0] for p in pairs]); y = np.array([p[1] for p in pairs])
            rho, p = spearmanr(x, y)
            res[key] = {"n": len(pairs), "spearman": float(rho), "p": float(p)}
            print(f"  {label} Grewar {key}: Spearman={rho:.3f} (n={len(pairs)}, p={p:.4g})")
    return res


def run(emb_file, name):
    X = np.load(emb_file)
    with open(OUT.parent / "antigenic_cartography" / "haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    meta = load_haplotype_metadata()
    print(f"--- {name} (CLS) ---")
    return {
        "wilks": wilks_validation(X, hap_ids, meta, name),
        "grewar": grewar_validation(X, hap_ids, meta, name),
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT / "output"
    results = {
        "DAPT_cls": run(base / "antigenic_cartography/haplotype_embeddings_cls.npy", "DAPT"),
        "raw_ESM2_cls": run(base / "antigenic_cartography_raw/haplotype_embeddings_cls.npy", "raw ESM2"),
    }
    with open(OUT / "g23_p3_cls.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("saved ->", OUT / "g23_p3_cls.json")
