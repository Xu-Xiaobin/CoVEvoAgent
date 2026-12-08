#!/usr/bin/env python
"""G23 P0 — metric optimization for antigenic cartography.

Quantify how much of the embedding-vs-titer correlation is recoverable via
distance transforms and learned projections, for DAPT and raw ESM2 embeddings:

  1. Monotone transforms of embedding distance (log / power) -> Spearman.
  2. Unsupervised low-dim PCA Euclidean distance -> Spearman (zero parameters).
  3. Supervised low-rank projection W fitted to titer distances: in-sample +
     leave-one-antigen-out cross-validated Spearman.

Outputs -> output/antigenic_cartography_v2/g23_p0_metric_optimization.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.build_antigenic_map import (  # noqa: E402
    load_haplotype_metadata, load_titer_distances, l2_normalize, TITER_LINEAGE_MAP,
)

RESULTS = {}


def load_embeddings_from(out_dir: Path):
    X = np.load(out_dir / "haplotype_embeddings_meanpool.npy")
    with open(out_dir / "haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    meta = load_haplotype_metadata()
    return X, hap_ids, meta


def get_matched_centroids(X, hap_ids, meta):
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
    C = np.stack([l2_normalize(X[idx].mean(axis=0, keepdims=True))[0] for _, idx in matched])
    return matched, C


def pair_distance_matrix(Z):
    return np.sqrt(np.maximum(0.0, ((Z**2).sum(1)[:, None] + (Z**2).sum(1)[None, :] - 2.0 * Z @ Z.T)))


def filter_pairs(C, titer_dist, idx_m):
    """Upper-triangle pairs with both distances defined (47 of 55 possible)."""
    iu = np.triu_indices(len(idx_m), k=1)
    d_emb_all = pair_distance_matrix(C)[iu]
    d_tit_all = titer_dist[np.ix_(idx_m, idx_m)][iu]
    valid = ~(np.isnan(d_emb_all) | np.isnan(d_tit_all))
    pairs = [(i, j) for k, (i, j) in enumerate(zip(iu[0], iu[1])) if valid[k]]
    return pairs, d_emb_all[valid], d_tit_all[valid]


def spearman_on_pairs(d_vec, y_vec):
    return float(spearmanr(d_vec, y_vec)[0])


def transform_spearman(pairs, C, d_titer):
    transforms = [
        ("raw", lambda x: x),
        ("sqrt", np.sqrt),
        ("log", lambda x: np.log(x + 1e-9)),
        ("square", lambda x: x**2),
        ("cube", lambda x: x**3),
        ("inverse", lambda x: 1.0 / (x + 1e-9)),
    ]
    d_emb = np.array([1.0 - float(np.dot(C[i], C[j])) for (i, j) in pairs])
    return {name: spearman_on_pairs(fn(d_emb), d_titer) for name, fn in transforms}


def pca_euclidean_spearman(pairs, C, d_titer, dims=(2, 4, 8, 16, 32, 64)):
    dims = [k for k in dims if 0 < k < C.shape[0]]
    if not dims:
        return {}
    Z = PCA(n_components=max(dims), random_state=42).fit_transform(C)
    out = {}
    for k in dims:
        Dk = pair_distance_matrix(Z[:, :k])
        d_vec = np.array([Dk[i, j] for (i, j) in pairs])
        out[str(k)] = spearman_on_pairs(d_vec, d_titer)
    return out


def learn_projection(pairs, C, d_titer, k=8, latent=64, epochs=1200, lr=2e-2, wd=1e-3, seed=42):
    """Low-rank linear projection d = ||A(z_i - z_j)|| fitted to titer distance.

    z = PCA(latent) of centroids; A in R^(k x latent). In-sample + leave-one-
    antigen-out CV Spearman (each fold trains on pairs of 10 antigens, tests
    on the held-out antigen's pairs).
    """
    rng = np.random.default_rng(seed)
    latent = min(latent, C.shape[0] - 1)
    Z = PCA(n_components=latent, random_state=42).fit_transform(C).astype(np.float64)
    pair_idx = {p: i for i, p in enumerate(pairs)}
    y = (d_titer / max(d_titer.max(), 1e-9)).astype(np.float64)

    def fit(Ztr, ytr, tr_pairs, epochs):
        A = (rng.standard_normal((k, latent)) * 0.05).astype(np.float64)
        for _ in range(epochs):
            g = np.zeros_like(A)
            for (i, j) in tr_pairs:
                diff_vec = Ztr[i] - Ztr[j]
                d = np.linalg.norm(A @ diff_vec)
                target = ytr[pair_idx[(i, j)] if (i, j) in pair_idx else pair_idx[(j, i)]]
                err = d - target
                if d > 1e-12:
                    g += 2.0 * err * np.outer(A @ diff_vec, diff_vec) / d
            A -= lr * (g / len(tr_pairs) + 2.0 * wd * A)
        return A

    def evals(A, test_pairs):
        d_vec = np.array([np.linalg.norm(A @ (Z[i] - Z[j])) for (i, j) in test_pairs])
        y_vec = np.array([y[pair_idx[(i, j)] if (i, j) in pair_idx else pair_idx[(j, i)]] for (i, j) in test_pairs])
        return spearman_on_pairs(d_vec, y_vec)

    A_in = fit(Z, y, pairs, epochs)
    r_in = evals(A_in, pairs)

    antigens = sorted({i for (i, j) in pairs} | {j for (i, j) in pairs})
    cv = []
    for leave in antigens:
        tr_pairs = [p for p in pairs if leave not in p]
        te_pairs = [p for p in pairs if leave in p]
        if not te_pairs:
            continue
        A_cv = fit(Z, y, tr_pairs, max(epochs // 2, 300))
        cv.append(evals(A_cv, te_pairs))
    return {
        "k": k, "latent": latent,
        "spearman_in_sample": r_in,
        "spearman_cv_mean": float(np.mean(cv)),
        "spearman_cv_std": float(np.std(cv)),
        "n_folds": len(cv),
    }


def run_model(name, out_dir):
    X, hap_ids, meta = load_embeddings_from(out_dir)
    matched, C = get_matched_centroids(X, hap_ids, meta)
    antigens, titer_dist = load_titer_distances()
    idx_m = [antigens.index(ag) for ag, _ in matched]
    pairs, d_emb, d_titer = filter_pairs(C, titer_dist, idx_m)
    res = {
        "n_antigens": len(matched),
        "n_pairs": len(pairs),
        "baseline_spearman_cosine": spearman_on_pairs(d_emb, d_titer),
        "transforms": transform_spearman(pairs, C, d_titer),
        "pca_euclidean": pca_euclidean_spearman(pairs, C, d_titer),
        "learned_projection": learn_projection(pairs, C, d_titer),
    }
    RESULTS[name] = res
    print(f"=== {name} (n_pairs={len(pairs)}) ===")
    print(f"  baseline cosine Spearman : {res['baseline_spearman_cosine']:.4f}")
    print(f"  transforms               : {res['transforms']}")
    print(f"  PCA-euclidean            : {res['pca_euclidean']}")
    print(f"  learned projection       : {res['learned_projection']}")


if __name__ == "__main__":
    base = str(paths.output_dir())
    run_model("DAPT", base / "antigenic_cartography")
    run_model("raw_ESM2", base / "antigenic_cartography_raw")
    out = base / "antigenic_cartography_v2"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "g23_p0_metric_optimization.json", "w") as fh:
        json.dump(RESULTS, fh, indent=2)
    print("saved ->", out / "g23_p0_metric_optimization.json")
