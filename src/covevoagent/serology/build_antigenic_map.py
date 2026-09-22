#!/usr/bin/env python
"""G12 — Antigenic cartography from DAPT embeddings.

Pipeline (plan_g12_g19.md):
  1. Slice RBD (Wuhan-Hu-1 Spike 319-541, 223 aa) from Step 8 unique haplotypes.
  2. Embed each RBD with the DAPT model (mean-pool over residue tokens + CLS).
  3. Pairwise distance matrix (cosine / euclidean).
  4. PCA / UMAP -> 2D antigenic map; annotate by lineage / variant epoch / first date.
  5. Quantitative validation vs Wilks et al. 2023 neutralization titers
     (esm_ft/data/G12_19/wilks2023_acorg/raw_data/titerdata.csv):
     Spearman + Mantel between titer-derived antigen distances and embedding distances.
  6. Project train/time_val/test haplotype centroids onto the map (DAPT drift).
  7. Compare embedding distances vs FastTree patristic distances.

Outputs -> esm_rbd_dapt/output/antigenic_cartography/

Usage:
  python scripts/build_antigenic_map.py --all
  python scripts/build_antigenic_map.py --embed        # stage 1 only
  python scripts/build_antigenic_map.py --reduce      # stages 2-3
  python scripts/build_antigenic_map.py --validate    # stages 4-6
"""
import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch


from covevoagent.models.model import (  # noqa: E402
    load_mlm_model, load_tokenizer, maybe_load_adapter, resolve_adapter_dir,
)
from covevoagent import paths

LOGGER = logging.getLogger("build_antigenic_map")

# ---- Paths (read-only inputs) -------------------------------------------------
STEP8_DIR = Path((str(paths.cache_dir() / "data_processing") + '/step8_phylogeny'))
HAPLOTYPE_FASTA = STEP8_DIR / "step8_unique_haplotypes.fasta"
HAPLOTYPE_SUMMARY = STEP8_DIR / "step8_haplotype_summary.tsv"
FASTTREE_NWK = STEP8_DIR / "step8_spike_fasttree_rooted.nwk"
DAPT_ADAPTER = (
    paths.output_dir() / "dapt/rbd_2022/best_adapter"
)
TITER_CSV = Path((str(paths.data_dir()) + '/G12_19/wilks2023_acorg/raw_data/titerdata.csv'))
ACE_MAP = Path((str(paths.data_dir()) + '/G12_19/wilks2023_acorg/maps/map_full.ace'))

OUT_DIR = paths.output_dir() / "antigenic_cartography"

RBD_START_1BASED = 319
RBD_END_1BASED = 541

TRAIN_END = "2022-12-31"
VAL_START = "2023-01-01"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"

# Titer antigens that map cleanly to a Pango lineage prefix (exact dot-boundary).
# D614G and single-mutation constructs (e.g. "B.1.1.7+E484K") are excluded here
# because they do not correspond to natural lineage centroids in our haplotypes.
TITER_LINEAGE_MAP = {
    "B.1.1.7": "B.1.1.7",
    "B.1.351": "B.1.351",
    "P.1": "P.1",
    "B.1.617.2": "B.1.617.2",
    "B.1.621": "B.1.621",
    "C.37": "C.37",
    "BA.1": "BA.1",
    "BA.1.1": "BA.1.1",
    "BA.2": "BA.2",
    "BA.2.12.1": "BA.2.12.1",
    "BA.3": "BA.3",
    "BA.4/BA.5": ("BA.4", "BA.5"),
}


def setup_logging():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "build_antigenic_map.log"
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    return log_path


def parse_fasta(path: Path) -> dict[str, str]:
    records = {}
    name = None
    chunks = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records[name] = "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
    if name is not None:
        records[name] = "".join(chunks)
    return records


def load_haplotype_metadata() -> dict[str, dict]:
    meta = {}
    with open(HAPLOTYPE_SUMMARY) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            meta[row["haplotype_id"]] = {
                "sample_count": int(row["sample_count"]),
                "first_date": row["first_date"],
                "last_date": row["last_date"],
                "dominant_lineage": row["dominant_lineage"],
            }
    return meta


def epoch_of(date_str: str) -> str:
    if not date_str:
        return "unknown"
    d = date_str[:10]
    if d <= TRAIN_END:
        return "train"
    if d <= VAL_END:
        return "time_val"
    if d >= TEST_START:
        return "test"
    return "unknown"


def slice_rbd(full_spike: str) -> str:
    return full_spike[RBD_START_1BASED - 1 : RBD_END_1BASED]


# ---- Stage 1: embed -----------------------------------------------------------
@torch.inference_mode()
def embed_rbds(model, tokenizer, sequences: list[str], batch_size: int = 32, device="cuda"):
    mean_pool = np.zeros((len(sequences), model.config.hidden_size), dtype=np.float32)
    cls_pool = np.zeros_like(mean_pool)
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start : start + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            output_hidden_states=True, return_dict=True,
        ).hidden_states[-1]  # (B, T, 1280)
        mask = enc["attention_mask"]  # (B, T)
        # exclude specials: ESM tokenizes <cls> seq <eos>; residue tokens have mask
        # and are positions 1..T-1 when eos is padded; use mask & exclude first token.
        res_mask = mask.clone()
        res_mask[:, 0] = 0  # drop <cls> from mean
        lengths = res_mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean = (hidden * res_mask.unsqueeze(-1)).sum(dim=1) / lengths
        cls_vec = hidden[:, 0, :]
        mean_pool[start : start + len(chunk)] = mean.float().cpu().numpy()
        cls_pool[start : start + len(chunk)] = cls_vec.float().cpu().numpy()
        if (start // batch_size) % 20 == 0:
            LOGGER.info("embedded %d/%d", min(start + batch_size, len(sequences)), len(sequences))
    return mean_pool, cls_pool


def stage_embed(adapter_path: str | None = DAPT_ADAPTER, model_tag: str = "DAPT"):
    t0 = time.time()
    records = parse_fasta(HAPLOTYPE_FASTA)
    hap_ids = sorted(records.keys())
    LOGGER.info("parsed %d haplotypes", len(hap_ids))
    rbd_seqs = []
    skipped = []
    for hid in hap_ids:
        rbd = slice_rbd(records[hid])
        if len(rbd) != 223:
            skipped.append((hid, len(rbd)))
            continue
        rbd_seqs.append(rbd)
    LOGGER.info("RBD slices: %d valid, %d skipped (len!=223): %s", len(rbd_seqs), len(skipped), skipped[:5])
    if not rbd_seqs:
        raise SystemExit("no valid RBD sequences")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(str(Path(str(paths.esm2_base_dir()))))
    base = load_mlm_model(str(Path(str(paths.esm2_base_dir()))))
    model = maybe_load_adapter(base, adapter_path, is_trainable=False)
    model = model.to(device).eval()
    if device == "cuda":
        model = model.to(torch.bfloat16)
    LOGGER.info("model loaded: %s (tag=%s, adapter=%s)", model.config._name_or_path, model_tag, adapter_path)

    mean_pool, cls_pool = embed_rbds(model, tokenizer, rbd_seqs, batch_size=32, device=device)

    np.save(OUT_DIR / "haplotype_embeddings_meanpool.npy", mean_pool)
    np.save(OUT_DIR / "haplotype_embeddings_cls.npy", cls_pool)
    with open(OUT_DIR / "haplotype_ids.txt", "w") as fh:
        fh.write("\n".join(hap_ids))
    with open(OUT_DIR / "haplotype_sequences.tsv", "w") as fh:
        for hid, seq in zip(hap_ids, rbd_seqs):
            fh.write(f"{hid}\t{seq}\n")
    LOGGER.info("saved embeddings: %s x %d in %.1fs", len(hap_ids), mean_pool.shape[1], time.time() - t0)


# ---- Stage 2-3: distance matrix + map ----------------------------------------
def load_embeddings():
    mean_pool = np.load(OUT_DIR / "haplotype_embeddings_meanpool.npy")
    with open(OUT_DIR / "haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    meta = load_haplotype_metadata()
    return mean_pool, hap_ids, meta


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def stage_reduce(model_tag: str = "DAPT"):
    from sklearn.decomposition import PCA

    mean_pool, hap_ids, meta = load_embeddings()
    X = l2_normalize(mean_pool)
    # cosine distance
    sim = X @ X.T
    sim = np.clip(sim, -1.0, 1.0)
    cos_dist = 1.0 - sim
    np.save(OUT_DIR / "distance_matrix_cosine.npy", cos_dist)
    euclid = np.sqrt(np.maximum(0.0, (X**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2.0 * sim))
    np.save(OUT_DIR / "distance_matrix_euclidean.npy", euclid)
    LOGGER.info("distance matrices saved: %s", (cos_dist.shape,))

    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X)
    np.save(OUT_DIR / "pca_coords.npy", pca_coords)
    LOGGER.info("PCA: explained variance %.4f + %.4f", *pca.explained_variance_ratio_)

    umap_coords = None
    try:
        import umap

        LOGGER.info("running UMAP (n_neighbors=15, cosine)...")
        umap_coords = umap.UMAP(
            n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42, n_components=2,
        ).fit_transform(X)
        np.save(OUT_DIR / "umap_coords.npy", umap_coords)
    except Exception as exc:  # pragma: no cover
        LOGGER.warning("UMAP failed, using PCA only: %s", exc)

    make_map_figures(pca_coords, umap_coords, hap_ids, meta, model_tag)


def make_map_figures(pca_coords, umap_coords, hap_ids, meta, model_tag: str = "DAPT"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [epoch_of(meta.get(h, {}).get("first_date", "")) for h in hap_ids]
    epoch_colors = {"train": "#1f77b4", "time_val": "#ff7f0e", "test": "#d62728", "unknown": "#bbbbbb"}
    epoch_order = ["train", "time_val", "test", "unknown"]

    # Top lineages for annotation
    counts = {}
    for h in hap_ids:
        ln = meta.get(h, {}).get("dominant_lineage", "?")
        counts[ln] = counts.get(ln, 0) + meta.get(h, {}).get("sample_count", 1)
    top_lineages = sorted(counts, key=counts.get, reverse=True)[:14]

    def plot(coords, title, fname):
        fig, ax = plt.subplots(figsize=(11, 9))
        for ep in epoch_order:
            idx = [i for i, e in enumerate(epochs) if e == ep]
            if not idx:
                continue
            ax.scatter(coords[idx, 0], coords[idx, 1], s=8, alpha=0.55,
                       c=epoch_colors[ep], label=f"{ep} (n={len(idx)})")
        # annotate top lineage centroids
        for ln in top_lineages:
            idx = [i for i, h in enumerate(hap_ids) if meta.get(h, {}).get("dominant_lineage") == ln]
            if len(idx) < 10:
                continue
            c = coords[idx].mean(axis=0)
            ax.annotate(ln, c, fontsize=8, alpha=0.85,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        ax.set_title(title)
        ax.set_xlabel("dim 1")
        ax.set_ylabel("dim 2")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname)
        fig.savefig(OUT_DIR / fname.replace(".png", ".pdf"))
        plt.close(fig)
        LOGGER.info("figure saved: %s", fname)

    plot(pca_coords, f"Antigenic map (PCA, {model_tag} embeddings, cosine)", "antigenic_map_pca.png")
    if umap_coords is not None:
        plot(umap_coords, f"Antigenic map (UMAP, {model_tag} embeddings, cosine)", "antigenic_map_umap.png")

    # variant centroids tsv
    rows = []
    for ln in top_lineages:
        idx = [i for i, h in enumerate(hap_ids) if meta.get(h, {}).get("dominant_lineage") == ln]
        if not idx:
            continue
        rows.append({
            "lineage": ln, "n_haplotypes": len(idx),
            "n_samples": int(sum(meta.get(h, {}).get("sample_count", 0) for h in [hap_ids[i] for i in idx])),
            "pca1": float(np.mean(pca_coords[idx, 0])), "pca2": float(np.mean(pca_coords[idx, 1])),
            "umap1": float(np.mean(umap_coords[idx, 0])) if umap_coords is not None else float("nan"),
            "umap2": float(np.mean(umap_coords[idx, 1])) if umap_coords is not None else float("nan"),
        })
    with open(OUT_DIR / "variant_centroids.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    LOGGER.info("variant centroids: %d lineages", len(rows))


# ---- Stage 4: validation vs Wilks titers -------------------------------------
def load_titer_distances():
    """Pairwise antigen distances from ID50 titers (mean |log2 drop| across sera)."""
    titers = {}
    with open(TITER_CSV) as fh:
        for row in csv.DictReader(fh):
            key = (row["ag"], row["SampleID"])
            try:
                titers[key] = float(row["ID50"])
            except ValueError:
                continue
    antigens = sorted({k[0] for k in titers})
    log2 = {k: np.log2(v) for k, v in titers.items()}
    dist = np.zeros((len(antigens), len(antigens)), dtype=np.float64)
    n_pairs = np.zeros_like(dist, dtype=int)
    sera = sorted({k[1] for k in titers})
    for s in sera:
        vals = {ag: log2.get((ag, s)) for ag in antigens}
        for i, a in enumerate(antigens):
            for j in range(i + 1, len(antigens)):
                b = antigens[j]
                if vals[a] is not None and vals[b] is not None:
                    dist[i, j] += abs(vals[a] - vals[b])
                    dist[j, i] += abs(vals[a] - vals[b])
                    n_pairs[i, j] += 1
                    n_pairs[j, i] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.where(n_pairs > 0, dist / np.maximum(n_pairs, 1), np.nan)
    return antigens, dist


def mantel_test(d1: np.ndarray, d2: np.ndarray, n_perm: int = 10000, seed: int = 42):
    """Permutation Mantel test (Spearman correlation of upper triangles)."""
    n = d1.shape[0]
    iu = np.triu_indices(n, k=1)
    x, y = d1[iu], d2[iu]
    valid = ~(np.isnan(x) | np.isnan(y))
    x, y = x[valid], y[valid]
    from scipy.stats import spearmanr
    rho, _ = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    count = 0
    perm_y = y.copy()
    for _ in range(n_perm):
        perm_y = rng.permutation(perm_y)
        r, _ = spearmanr(x, perm_y)
        if r >= rho:
            count += 1
    return rho, (count + 1) / (n_perm + 1), int(valid.sum())


def stage_validate(model_tag: str = "DAPT"):
    from scipy.stats import spearmanr

    mean_pool, hap_ids, meta = load_embeddings()
    X = l2_normalize(mean_pool)

    # --- titer distances vs embedding distances ---
    antigens, titer_dist = load_titer_distances()
    LOGGER.info("titer matrix: %d antigens, %d sera", len(antigens), titer_dist.shape[0])

    # map antigen -> haplotype centroid (mean embedding over matched lineages)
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
    LOGGER.info("antigens matched to haplotypes: %s", [(ag, len(idx)) for ag, idx in matched])

    if len(matched) < 3:
        raise SystemExit("too few matched antigens for validation")

    # embedding distance between matched-antigen centroids
    n_m = len(matched)
    emb_dist = np.zeros((n_m, n_m), dtype=np.float64)
    for i in range(n_m):
        for j in range(i + 1, n_m):
            c1 = X[matched[i][1]].mean(axis=0)
            c2 = X[matched[j][1]].mean(axis=0)
            c1 /= np.linalg.norm(c1)
            c2 /= np.linalg.norm(c2)
            emb_dist[i, j] = emb_dist[j, i] = 1.0 - float(c1 @ c2)

    idx_m = [antigens.index(ag) for ag, _ in matched]
    titer_sub = titer_dist[np.ix_(idx_m, idx_m)]
    rho_titer, p_mantel, n_valid = mantel_test(titer_sub, emb_dist, n_perm=10000)
    LOGGER.info("titer-vs-embedding: Spearman=%.4f Mantel p=%.4g (n_pairs=%d)",
                rho_titer, p_mantel, n_valid)

    # per-antigen distances table
    rows = []
    for i in range(n_m):
        for j in range(i + 1, n_m):
            rows.append({
                "ag_a": matched[i][0], "ag_b": matched[j][0],
                "titer_distance": float(titer_sub[i, j]),
                "embedding_distance": float(emb_dist[i, j]),
            })
    with open(OUT_DIR / "validation_titer_vs_embedding.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    # --- MDS antigenic map from titers (Racmacs-style cartography, no R needed) ---
    mds_rho = None
    try:
        mds_rho = compare_mds_map(antigens, titer_dist, emb_dist, idx_m, matched, model_tag)
    except Exception as exc:
        LOGGER.warning("MDS map comparison skipped: %s", exc)

    # --- DAPT time-window drift ---
    drift = {}
    for ep in ["train", "time_val", "test"]:
        idx = [i for i, h in enumerate(hap_ids) if epoch_of(meta.get(h, {}).get("first_date", "")) == ep]
        drift[ep] = len(idx)
    LOGGER.info("epoch haplotype counts: %s", drift)
    pca_coords = np.load(OUT_DIR / "pca_coords.npy")
    epoch_centroids = {}
    for ep in ["train", "time_val", "test"]:
        idx = [i for i, h in enumerate(hap_ids) if epoch_of(meta.get(h, {}).get("first_date", "")) == ep]
        if idx:
            epoch_centroids[ep] = pca_coords[idx].mean(axis=0)
    drift_dist = {}
    if {"train", "time_val", "test"} <= set(epoch_centroids):
        drift_dist["train_to_time_val"] = float(np.linalg.norm(epoch_centroids["train"] - epoch_centroids["time_val"]))
        drift_dist["time_val_to_test"] = float(np.linalg.norm(epoch_centroids["time_val"] - epoch_centroids["test"]))
        drift_dist["train_to_test"] = float(np.linalg.norm(epoch_centroids["train"] - epoch_centroids["test"]))
    LOGGER.info("epoch drift (PCA-space centroid distances): %s", drift_dist)
    plot_epoch_drift(pca_coords, hap_ids, meta, epoch_centroids, model_tag)

    # --- tree comparison ---
    tree_res = compare_with_tree(X)
    if tree_res is not None:
        tree_patristic, tree_emb = tree_res
        tree_rho, _ = spearmanr(tree_emb, tree_patristic)
        LOGGER.info("embedding-vs-fasttree patristic: Spearman=%.4f (n=%d)", tree_rho, len(tree_patristic))
        tree_report = {"spearman_embedding_vs_patristic": float(tree_rho), "n_pairs": int(len(tree_patristic))}
    else:
        tree_report = {"spearman_embedding_vs_patristic": None, "n_pairs": 0}
        LOGGER.warning("tree comparison skipped (no matched tips)")

    # --- validation report ---
    report = {
        "stage": f"G12 antigenic cartography validation ({model_tag})",
        "n_haplotypes_embedded": len(hap_ids),
        "embedding_dim": int(mean_pool.shape[1]),
        "titer_validation": {
            "n_antigens_matched": n_m,
            "spearman_titer_vs_embedding": float(rho_titer),
            "mantel_p": float(p_mantel),
            "n_pairs": int(n_valid),
            "note": "titer distance = mean |log2 ID50| drop across sera; D614G/single-mutation antigens excluded (no clean lineage mapping)",
        },
        "mds_map_spearman": (float(mds_rho) if mds_rho is not None else None),
        "epoch_drift": drift_dist,
        "epoch_haplotype_counts": drift,
        "tree_comparison": tree_report,
    }
    with open(OUT_DIR / "validation_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    LOGGER.info("validation_report.json saved")


def compare_mds_map(antigens, titer_dist, emb_dist, idx_m, matched, model_tag: str = "DAPT"):
    """Fit an antigenic map from titers via metric MDS (Racmacs-style) and
    correlate its pairwise distances with embedding distances."""
    from sklearn.manifold import MDS

    n_m = len(matched)
    sub = titer_dist[np.ix_(idx_m, idx_m)].copy()
    n_nan = int(np.isnan(sub).sum())
    if n_nan > 0:
        fill = np.nanmean(sub)
        sub = np.where(np.isnan(sub), fill, sub)
        LOGGER.info("MDS: filled %d NaN titer distances with mean %.3f", n_nan, fill)
    np.fill_diagonal(sub, 0.0)
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42,
              normalized_stress="auto", max_iter=2000, eps=1e-9)
    coords = mds.fit_transform(sub)
    np.save(OUT_DIR / "titer_mds_coords.npy", coords)
    names = [ag for ag, _ in matched]
    with open(OUT_DIR / "titer_mds_antigens.txt", "w") as fh:
        fh.write("\n".join(names))
    mds_dist = np.zeros((n_m, n_m), dtype=np.float64)
    for i in range(n_m):
        for j in range(i + 1, n_m):
            mds_dist[i, j] = mds_dist[j, i] = float(np.linalg.norm(coords[i] - coords[j]))
    rho, p, nv = mantel_test(mds_dist, emb_dist, n_perm=10000)
    LOGGER.info("titer-MDS-map-vs-embedding: Spearman=%.4f Mantel p=%.4g (n_pairs=%d)", rho, p, nv)
    # side-by-side figure
    plot_titer_vs_embedding(coords, names, emb_dist, matched, model_tag)
    return rho


def plot_titer_vs_embedding(mds_coords, names, emb_dist, matched, model_tag: str = "DAPT"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    ax = axes[0]
    ax.scatter(mds_coords[:, 0], mds_coords[:, 1], s=60)
    for i, nm in enumerate(names):
        ax.annotate(nm, (mds_coords[i, 0], mds_coords[i, 1]),
                    textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_title("Antigenic map from Wilks titers (metric MDS)")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")

    ax = axes[1]
    n = len(matched)
    for i in range(n):
        for j in range(i + 1, n):
            ax.scatter(emb_dist[i, j], np.linalg.norm(mds_coords[i] - mds_coords[j]), s=10, alpha=0.7)
    ax.set_xlabel(f"embedding distance ({model_tag}, cosine)")
    ax.set_ylabel("MDS map distance (titers)")
    ax.set_title(f"Titer map distance vs embedding distance ({model_tag})")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "titer_mds_vs_embedding.png")
    fig.savefig(OUT_DIR / "titer_mds_vs_embedding.pdf")
    plt.close(fig)
    LOGGER.info("figure saved: titer_mds_vs_embedding.png")


def plot_epoch_drift(pca_coords, hap_ids, meta, epoch_centroids, model_tag: str = "DAPT"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 9))
    epoch_colors = {"train": "#1f77b4", "time_val": "#ff7f0e", "test": "#d62728"}
    for ep, c in epoch_colors.items():
        idx = [i for i, h in enumerate(hap_ids) if epoch_of(meta.get(h, {}).get("first_date", "")) == ep]
        if idx:
            ax.scatter(pca_coords[idx, 0], pca_coords[idx, 1], s=6, alpha=0.4, c=c, label=f"{ep} (n={len(idx)})")
    for ep in ["train", "time_val", "test"]:
        if ep in epoch_centroids:
            c = epoch_centroids[ep]
            ax.scatter(*c, marker="X", s=220, c=epoch_colors[ep], edgecolors="black", zorder=5)
            ax.annotate(ep.upper(), c, textcoords="offset points", xytext=(8, 8), fontsize=12, fontweight="bold")
    if {"train", "time_val"} <= set(epoch_centroids):
        ax.plot([epoch_centroids["train"][0], epoch_centroids["time_val"][0]],
                [epoch_centroids["train"][1], epoch_centroids["time_val"][1]], "k--", lw=1.2, alpha=0.6)
    if {"time_val", "test"} <= set(epoch_centroids):
        ax.plot([epoch_centroids["time_val"][0], epoch_centroids["test"][0]],
                [epoch_centroids["time_val"][1], epoch_centroids["test"][1]], "k--", lw=1.2, alpha=0.6)
    ax.set_title(f"{model_tag} embedding drift across time windows (PCA)")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "epoch_drift_pca.png")
    fig.savefig(OUT_DIR / "epoch_drift_pca.pdf")
    plt.close(fig)
    LOGGER.info("figure saved: epoch_drift_pca.png")


def compare_with_tree(X: np.ndarray, max_pairs: int = 500000, seed: int = 42):
    """Spearman between embedding cosine distance and FastTree patristic distance.

    LCA via root-to-tip ancestor lists; pair sampling bounds runtime.
    """
    from Bio import Phylo

    tree = Phylo.read(FASTTREE_NWK, "newick")
    tips = tree.get_terminals()
    with open(OUT_DIR / "haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    hap_set = set(hap_ids)
    keep = [t for t in tips if t.name in hap_set]
    if len(keep) < 100:
        LOGGER.warning("too few tree tips match embeddings (%d)", len(keep))
        return None
    n = len(keep)
    keep_names = [t.name for t in keep]
    tip_pos = {t.name: i for i, t in enumerate(keep)}
    LOGGER.info("tree tips matched to embeddings: %d", n)

    # root-to-node ancestor lists + cumulative branch length
    anc_lists = {}   # id(node) -> tuple of node ids from root (inclusive)
    cum_len = {}     # id(node) -> branch length sum from root to node
    def dfs(node, anc, clen):
        anc_lists[id(node)] = anc
        cum_len[id(node)] = clen
        for ch in node.clades:
            dfs(ch, anc + (id(ch),), clen + (ch.branch_length or 0.0))
    dfs(tree.root, (id(tree.root),), 0.0)

    rng = np.random.default_rng(seed)
    # sample pairs (i < j)
    n_total_pairs = n * (n - 1) // 2
    n_pairs = min(max_pairs, n_total_pairs)
    idxs = np.triu_indices(n, k=1)
    chosen = rng.choice(n_total_pairs, size=n_pairs, replace=False)
    pair_i = idxs[0][chosen]
    pair_j = idxs[1][chosen]

    patristic = np.zeros(n_pairs, dtype=np.float64)
    emb_dist = np.zeros(n_pairs, dtype=np.float64)
    sim = X @ X.T
    cos_d = 1.0 - np.clip(sim, -1.0, 1.0)
    for k in range(n_pairs):
        a_id = id(keep[pair_i[k]])
        b_id = id(keep[pair_j[k]])
        anc_a, anc_b = anc_lists[a_id], anc_lists[b_id]
        # common prefix (root side) = LCA
        lca = None
        for x, y in zip(anc_a, anc_b):
            if x != y:
                break
            lca = x
        patristic[k] = (cum_len[a_id] - cum_len[lca]) + (cum_len[b_id] - cum_len[lca])
        emb_dist[k] = cos_d[pair_i[k], pair_j[k]]
        if (k % 100000) == 0:
            LOGGER.info("tree pair sampling %d/%d", k, n_pairs)
    np.save(OUT_DIR / "tree_patristic_sample.npy", patristic)
    np.save(OUT_DIR / "tree_embedding_sample.npy", emb_dist)
    return patristic, emb_dist


def parse_args():
    p = argparse.ArgumentParser(description="G12 antigenic cartography from ESM2 embeddings (DAPT or raw)")
    p.add_argument("--embed", action="store_true", help="stage 1: slice RBD + embed")
    p.add_argument("--reduce", action="store_true", help="stages 2-3: distances + PCA/UMAP figures")
    p.add_argument("--validate", action="store_true", help="stages 4-6: titers + drift + tree")
    p.add_argument("--all", action="store_true", help="run all stages")
    p.add_argument("--adapter", default=None,
                   help="LoRA adapter dir; 'none'/'raw' = raw ESM2 without adapter (default: DAPT best adapter)")
    p.add_argument("--out-dir", default=None, help="output directory (default: output/antigenic_cartography)")
    p.add_argument("--tag", default=None, help="model tag used in figures/reports (default: 'DAPT' or 'raw ESM2')")
    return p.parse_args()


def main():
    args = parse_args()
    global OUT_DIR
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    if args.adapter is None:
        adapter_path = DAPT_ADAPTER
    elif args.adapter in ("none", "raw"):
        adapter_path = None
    else:
        adapter_path = args.adapter
    model_tag = args.tag or ("raw ESM2" if adapter_path is None else "DAPT")
    setup_logging()
    LOGGER.info("run config: adapter=%s tag=%s out_dir=%s", adapter_path, model_tag, OUT_DIR)
    if args.all or args.embed:
        stage_embed(adapter_path, model_tag)
    if args.all or args.reduce:
        stage_reduce(model_tag)
    if args.all or args.validate:
        stage_validate(model_tag)
    if not (args.all or args.embed or args.reduce or args.validate):
        LOGGER.error("no stage selected; use --all")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
