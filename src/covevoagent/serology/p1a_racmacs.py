#!/usr/bin/env python
"""G23 P1a — Racmacs-style standard cartography + Procrustes alignment.

1. Titer map: metric MDS on the 11 matched-antigen titer distance submatrix
   (same Racmacs-style fit as before) -> reference antigen coordinates.
2. Embedding map: metric MDS on embedding centroid distances -> coordinates.
3. scipy Procrustes alignment (rotation + reflection + scale) of embedding map
   onto the titer map -> per-antigen positional error (residuals).
4. Bootstrap CIs: (a) resample sera -> refit titer MDS; (b) resample haplotypes
   -> refit embedding MDS; align each bootstrap to reference, report 95%
   confidence radii per antigen.

Outputs -> output/antigenic_cartography_v2/g23_p1a_racmacs.{json,tsv}
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import procrustes
from sklearn.manifold import MDS
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.build_antigenic_map import (  # noqa: E402
    load_haplotype_metadata, load_titer_distances, l2_normalize, TITER_LINEAGE_MAP,
)

N_BOOT = 200
SEED = 42
RESULTS = {}


def load_embeddings_from(out_dir: Path):
    X = np.load(out_dir / "haplotype_embeddings_meanpool.npy")
    with open(out_dir / "haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    meta = load_haplotype_metadata()
    return X, hap_ids, meta


def get_matched_indices(hap_ids, meta):
    antigens, _ = load_titer_distances()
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
    return matched


def mds_fit(D, n=2, seed=SEED):
    D = np.array(D, dtype=np.float64)
    D = D.copy()
    np.fill_diagonal(D, 0.0)
    m = MDS(n_components=n, dissimilarity="precomputed", random_state=seed,
            normalized_stress="auto", max_iter=2000, eps=1e-9)
    return m.fit_transform(D)


def run_model(name, out_dir):
    X, hap_ids, meta = load_embeddings_from(out_dir)
    matched = get_matched_indices(hap_ids, meta)
    antigens, titer_dist = load_titer_distances()
    idx_m = [antigens.index(ag) for ag, _ in matched]
    n = len(matched)

    # --- titer map (reference) ---
    sub = titer_dist[np.ix_(idx_m, idx_m)].copy()
    nan_mask = np.isnan(sub)
    if nan_mask.sum() > 0:
        sub[nan_mask] = np.nanmean(sub)
    np.fill_diagonal(sub, 0.0)
    titer_map = mds_fit(sub)

    # --- embedding map ---
    C = np.stack([l2_normalize(X[idx].mean(axis=0, keepdims=True))[0] for _, idx in matched])
    D_emb = np.sqrt(np.maximum(0.0, ((C**2).sum(1)[:, None] + (C**2).sum(1)[None, :] - 2.0 * C @ C.T)))
    emb_map = mds_fit(D_emb)

    # --- Procrustes alignment: emb -> titer ---
    titer_a, emb_aligned, disparity = procrustes(titer_map, emb_map)
    per_antigen_err = np.linalg.norm(titer_a - emb_aligned, axis=1)
    rmse = float(np.sqrt(disparity / n))

    # --- bootstrap: sera resampling -> titer map CIs ---
    rng = np.random.default_rng(SEED)
    sera = list(titer_dist.shape[0] * [None])  # placeholder
    # reload full titer data to resample sera
    titer_rows = {}
    with open((str(paths.data_dir()) + '/G12_19/wilks2023_acorg/raw_data/titerdata.csv')) as fh:
        import csv
        for row in csv.DictReader(fh):
            key = (row["ag"], row["SampleID"])
            try:
                titer_rows[key] = float(row["ID50"])
            except ValueError:
                continue
    all_sera = sorted({k[1] for k in titer_rows})
    all_ags = [antigens.index(ag) for ag, _ in matched]

    def titer_sub_from_sera(sera_subset):
        D = np.full((n, n), np.nan)
        for i, a in enumerate(matched):
            for j in range(i + 1, n):
                b = matched[j]
                vals = []
                for s in sera_subset:
                    v_a = titer_rows.get((a[0], s))
                    v_b = titer_rows.get((b[0], s))
                    if v_a is not None and v_b is not None:
                        vals.append(abs(np.log2(v_a) - np.log2(v_b)))
                if vals:
                    D[i, j] = D[j, i] = float(np.mean(vals))
        if np.isnan(D).sum() > 0:
            D = np.where(np.isnan(D), np.nanmean(D), D)
        return D

    sera_boot = []
    emb_boot = []
    for b in range(N_BOOT):
        # (a) sera bootstrap
        ss = rng.choice(all_sera, size=len(all_sera), replace=True)
        Dt = titer_sub_from_sera(ss)
        m = mds_fit(Dt, seed=int(rng.integers(0, 2**31)))
        m_t, m_a, _ = procrustes(titer_map, m)
        sera_boot.append(m_a)
        # (b) haplotype bootstrap per antigen group
        Cb = []
        for _, idx in matched:
            samp = rng.choice(idx, size=min(len(idx), 200), replace=True)
            Cb.append(l2_normalize(X[samp].mean(axis=0, keepdims=True))[0])
        Cb = np.stack(Cb)
        Db = np.sqrt(np.maximum(0.0, ((Cb**2).sum(1)[:, None] + (Cb**2).sum(1)[None, :] - 2.0 * Cb @ Cb.T)))
        me = mds_fit(Db, seed=int(rng.integers(0, 2**31)))
        m_t, m_a, _ = procrustes(titer_map, me)
        emb_boot.append(m_a)

    def ci_radii(boot_coords, ref):
        boot_coords = np.stack(boot_coords)
        radii = []
        for k in range(n):
            d = np.linalg.norm(boot_coords[:, k, :] - ref[k], axis=1)
            radii.append(float(np.percentile(d, 95)))
        return radii

    sera_radii = ci_radii(sera_boot, titer_a)
    emb_radii = ci_radii(emb_boot, titer_a)

    res = {
        "n_antigens": n,
        "procrustes": {
            "rmse": rmse,
            "per_antigen_error": {matched[i][0]: float(per_antigen_err[i]) for i in range(n)},
            "mean_abs_error": float(np.mean(per_antigen_err)),
            "max_error": float(np.max(per_antigen_err)),
        },
        "bootstrap": {
            "n_boot": N_BOOT,
            "sera_95ci_radius": {matched[i][0]: sera_radii[i] for i in range(n)},
            "haplotype_95ci_radius": {matched[i][0]: emb_radii[i] for i in range(n)},
        },
        "titer_map_coords": {matched[i][0]: titer_a[i].tolist() for i in range(n)},
        "embedding_map_coords_aligned": {matched[i][0]: emb_aligned[i].tolist() for i in range(n)},
    }
    RESULTS[name] = res
    print(f"=== {name} ===")
    print(f"  Procrustes RMSE = {rmse:.4f} (mean abs err {np.mean(per_antigen_err):.4f}, max {np.max(per_antigen_err):.4f})")
    print(f"  sera CI radii: {dict(zip([a[0] for a in matched], np.round(sera_radii, 3)))}")
    print(f"  haplotype CI radii: {dict(zip([a[0] for a in matched], np.round(emb_radii, 3)))}")
    for i in range(n):
        print(f"    {matched[i][0]:10s} err={per_antigen_err[i]:.4f}  seraCI={sera_radii[i]:.3f}  hapCI={emb_radii[i]:.3f}")


if __name__ == "__main__":
    base = str(paths.output_dir())
    run_model("DAPT", base / "antigenic_cartography")
    run_model("raw_ESM2", base / "antigenic_cartography_raw")
    out = base / "antigenic_cartography_v2"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "g23_p1a_racmacs.json", "w") as fh:
        json.dump(RESULTS, fh, indent=2)
    print("saved ->", out / "g23_p1a_racmacs.json")
