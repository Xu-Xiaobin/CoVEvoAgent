#!/usr/bin/env python
"""G23 P2 — titer data extension: validate embeddings against Grewar et al.
(2024, bioRxiv 2024.04.05.588359) "Antigenic cartography using hamster sera
identifies SARS-CoV-2 JN.1 evasion..." Table S1.

Table S1: antigenic distances (antigenic units) from D614G to each variant,
fitted on human primary-infection sera (n=84), hamster sera (n=82), and a
merged map (n=166). Covers the XBB/EG.5/JN.1 era missing from Wilks 2023.

Protocol:
  1. For each Table S1 variant, take the haplotype centroid embedding
     (dominant-lineage prefix match in the 8,050 Step 8 haplotypes).
  2. D614G reference = B.1 centroid (B.1 carries D614G).
  3. Embedding distance = 1 - cos(centroid_v, centroid_B1).
  4. Spearman(antigenic distance, embedding distance) for the human and
     merged maps; DAPT and raw ESM2 embeddings.

Outputs -> output/antigenic_cartography_v2/g23_p2_titers.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.build_antigenic_map import load_haplotype_metadata, l2_normalize  # noqa: E402

# Table S1 (Grewar et al. 2024): antigenic distance to D614G (human / merged).
TABLE_S1 = {
    "B.1.1.7": (0.6, 0.7), "B.1.351": (3.8, 3.6), "P.1": (3.3, 3.1),
    "B.1.526": (2.3, 2.1), "B.1.427": (0.6, 0.3), "B.1.617.2": (1.5, 1.4),
    "C.37": (1.3, 1.1), "B.1.621": (3.6, 3.4),
    "BA.1": (7.0, 6.3), "BA.1.1": (7.3, 7.0), "BA.2": (6.4, 6.0),
    "BA.2.12.1": (6.4, 6.1), "BA.4/BA.5": (5.9, 6.3),
    "XBB": (None, 7.4), "XBB.1.16": (None, 7.9), "XBB.1.5": (None, 7.0),
    "XBB.2.3": (None, 7.6), "EG.5": (None, 7.5), "EG.5.1": (None, 7.3),
    "JN.1": (None, 6.6),
}
# lineage prefixes to match in the 8,050 haplotypes
VARIANT_PREFIXES = {
    "B.1.1.7": ["B.1.1.7"], "B.1.351": ["B.1.351"], "P.1": ["P.1"],
    "B.1.526": ["B.1.526"], "B.1.427": ["B.1.427", "B.1.429"],
    "B.1.617.2": ["B.1.617.2"], "C.37": ["C.37"], "B.1.621": ["B.1.621"],
    "BA.1": ["BA.1"], "BA.1.1": ["BA.1.1"], "BA.2": ["BA.2"],
    "BA.2.12.1": ["BA.2.12.1"], "BA.4/BA.5": ["BA.4", "BA.5"],
    "XBB": ["XBB"], "XBB.1.16": ["XBB.1.16"], "XBB.1.5": ["XBB.1.5"],
    "XBB.2.3": ["XBB.2.3"], "EG.5": ["EG.5"], "EG.5.1": ["EG.5.1"],
    "JN.1": ["JN.1"],
}
D614G_REPRESENTATIVE = ["B.1"]  # B.1 lineage carries D614G


def lineage_counts(meta):
    from collections import Counter
    c = Counter()
    for h, m in meta.items():
        c[m["dominant_lineage"]] += 1
    return c


def centroid_for(X, hap_ids, meta, prefixes):
    idx = []
    for i, h in enumerate(hap_ids):
        ln = meta.get(h, {}).get("dominant_lineage", "")
        for p in prefixes:
            if ln == p or ln.startswith(p + "."):
                idx.append(i)
                break
    if len(idx) < 5:
        return None, len(idx)
    return l2_normalize(X[idx].mean(axis=0, keepdims=True))[0], len(idx)


def run_model(name, out_dir):
    X = np.load(out_dir / "haplotype_embeddings_meanpool.npy")
    with open(out_dir / "haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    meta = load_haplotype_metadata()

    b1, n_b1 = centroid_for(X, hap_ids, meta, D614G_REPRESENTATIVE)
    if b1 is None:
        raise SystemExit("no B.1 haplotypes")
    rows, d_h, d_m = [], [], []
    for var, (h_dist, m_dist) in TABLE_S1.items():
        c, n = centroid_for(X, hap_ids, meta, VARIANT_PREFIXES[var])
        if c is None:
            print(f"  [skip] {var}: <5 haplotypes")
            continue
        d_emb = 1.0 - float(c @ b1)
        rows.append({"variant": var, "n_haplotypes": n,
                     "antigenic_dist_human": h_dist, "antigenic_dist_merged": m_dist,
                     "embedding_dist_to_B1": d_emb})
        if h_dist is not None:
            d_h.append((d_emb, h_dist))
        if m_dist is not None:
            d_m.append((d_emb, m_dist))

    res = {"n_variants": len(rows), "rows": rows}
    for key, pairs, nlabel in [("human_map", d_h, "human"), ("merged_map", d_m, "merged")]:
        if len(pairs) >= 5:
            x = np.array([p[0] for p in pairs])
            y = np.array([p[1] for p in pairs])
            rho, p = spearmanr(x, y)
            res[key] = {"n": len(pairs), "spearman": float(rho), "p": float(p)}
            print(f"  {name} vs {nlabel} map: Spearman={rho:.3f} (n={len(pairs)}, p={p:.4g})")
        else:
            res[key] = {"n": len(pairs), "spearman": None, "p": None}
    # per-variant rows printed
    for r in rows:
        print(f"    {r['variant']:10s} n={r['n_haplotypes']:4d} "
              f"human={r['antigenic_dist_human']} merged={r['antigenic_dist_merged']} "
              f"emb={r['embedding_dist_to_B1']:.4f}")
    return res


if __name__ == "__main__":
    base = str(paths.output_dir())
    out = base / "antigenic_cartography_v2"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    print("--- DAPT ---")
    results["DAPT"] = run_model("DAPT", base / "antigenic_cartography")
    print("--- raw ESM2 ---")
    results["raw_ESM2"] = run_model("raw ESM2", base / "antigenic_cartography_raw")
    with open(out / "g23_p2_titers.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("saved ->", out / "g23_p2_titers.json")
