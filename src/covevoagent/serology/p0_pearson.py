#!/usr/bin/env python
"""G23 P0 addendum — Pearson across monotone transforms (Spearman is transform-invariant)."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.p0_metric import load_embeddings_from, get_matched_centroids, pair_distance_matrix  # noqa: E402
from covevoagent.serology.build_antigenic_map import load_titer_distances  # noqa: E402

TRANSFORMS = [
    ("raw", lambda x: x),
    ("sqrt", np.sqrt),
    ("log", lambda x: np.log(x + 1e-9)),
    ("square", lambda x: x**2),
    ("cube", lambda x: x**3),
]

def main():
    for name, out_dir in [("DAPT", ROOT / "output/antigenic_cartography"),
                          ("raw_ESM2", ROOT / "output/antigenic_cartography_raw")]:
        X, hap_ids, meta = load_embeddings_from(out_dir)
        matched, C = get_matched_centroids(X, hap_ids, meta)
        antigens, titer_dist = load_titer_distances()
        idx_m = [antigens.index(ag) for ag, _ in matched]
        iu = np.triu_indices(len(matched), k=1)
        d_emb = np.array([1.0 - float(C[i] @ C[j]) for i, j in zip(*iu)])
        d_tit = titer_dist[np.ix_(idx_m, idx_m)][iu]
        v = ~(np.isnan(d_emb) | np.isnan(d_tit))
        d_emb, d_tit = d_emb[v], d_tit[v]
        print(f"=== {name} (Pearson across transforms, n={len(d_emb)}) ===")
        for tname, fn in TRANSFORMS:
            print(f"  {tname:6s} Pearson = {pearsonr(fn(d_emb), d_tit)[0]:.4f}")

if __name__ == "__main__":
    main()
