# -*- coding: utf-8 -*-
"""G33 — haplotype retrieval for the reporting layer, with its measured limitation attached.

This exposes nearest-neighbour lookup over the project's 8,050-haplotype embedding store. The
evaluation that accompanied it is a **negative result**, so the tool returns its own caveat in the
payload rather than leaving the reader to assume the neighbours mean what a vector search usually
means:

  * embedding similarity is **negatively** correlated with mutation-set similarity
    (Spearman -0.091, AUC 0.309 against "above-median Jaccard") — closer in embedding space does NOT
    mean sharing more mutations;
  * its top-10 agrees with the mutation-set-Jaccard top-10 only 25% of the time, and its neighbours
    have *lower* mean mutation-set similarity (0.450 vs 0.468);
  * the same holds for the raw-ESM embedding branch (-0.101), so this is not a DAPT artefact.

Mechanistic reading: the embedding describes the whole RBD, the mutation set describes only where the
two sequences differ, and two distinct haplotypes carry few mutations either way — so the two notions
of "similar" are different relations, not noisy versions of one.

The store is also corpus-limited: it is the 2019-2022 DAPT window, so it has no 2023+ neighbours by
construction, and 72.5% of indexed records are only partly covered by the scored mutation pool.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from covevoagent import paths

IDX = paths.output_dir() / "prospective/g33_retrieval"
PARQUET = None

_entries = None
_matrix = None


def _load():
    global _entries, _matrix
    if _entries is None:
        import json
        index_file = IDX / "index_entries.json"
        matrix_file = IDX / "index_embeddings_norm.npy"
        if not index_file.exists() or not matrix_file.exists():
            return None, None
        _entries = json.loads(index_file.read_text())["entries"]
        _matrix = np.load(matrix_file)
    return _entries, _matrix


def retrieve(mutations: list[str], k: int = 5) -> dict:
    """Nearest haplotypes to a query mutation set, by embedding (with the caveat) and by overlap."""
    entries, X = _load()
    q = {m.strip().upper() for m in mutations if m and m.strip()}
    if entries is None:
        return {
            "available": False,
            "reason": "haplotype index is not shipped with the public release",
            "index_dir": str(IDX),
            "query_mutations": sorted(q),
            "retrieval_caveat": ("The G33 retrieval branch was a measured negative even when the index "
                                 "was present; it is retained as an optional context tool, not a scorer."),
        }
    if not q:
        return {"available": False, "reason": "empty query"}
    rows = np.array([e["row"] for e in entries], dtype=int)
    # --- embedding branch: the query is built as the embedding of the nearest indexed record is not
    # available for an arbitrary mutation set, so the honest query is the centroid of the embeddings
    # of the records that CONTAIN the queried mutations (documented, not hidden).
    containing = [i for i, e in enumerate(entries) if q & set(e["mutations"])]
    emb_out = []
    if containing:
        c = X[containing].mean(axis=0)
        c = c / (np.linalg.norm(c) + 1e-12)
        sims = X @ c
        for i in np.argsort(-sims)[:k]:
            e = entries[int(i)]
            emb_out.append({"haplotype_id": e["haplotype_id"], "cosine": round(float(sims[i]), 4),
                            "n_mutations": e["n_mutations"], "n_scored": e["n_scored"],
                            "mutations": e["mutations"][:20]})
    # --- overlap branch: the tool the project already had
    scored = []
    for e in entries:
        s = set(e["mutations"])
        u = s | q
        j = len(s & q) / len(u) if u else 0.0
        if j > 0:
            scored.append((j, e))
    scored.sort(key=lambda kv: -kv[0])
    overlap_out = [{"haplotype_id": e["haplotype_id"], "jaccard": round(j, 4),
                    "shared": sorted(set(e["mutations"]) & q)[:10],
                    "n_mutations": e["n_mutations"], "mean_z": e["mean_z"],
                    "annotated": e["annotated"]} for j, e in scored[:k]]
    return {
        "query_mutations": sorted(q),
        "embedding_neighbours": emb_out,
        "mutation_overlap_neighbours": overlap_out,
        "n_indexed": len(entries),
        "retrieval_caveat": ("MEASURED NEGATIVE: embedding similarity is negatively correlated with "
                             "mutation-set similarity (Spearman -0.091, top-10 agreement 25%), so the "
                             "embedding branch is NOT a substitute for the overlap branch. Use the "
                             "overlap neighbours for claims about shared mutations; treat the embedding "
                             "neighbours as sequence-level context only."),
        "corpus_caveat": ("index spans the 2019-2022 DAPT corpus only — a neighbour cannot be later "
                          "than 2022, and no lineage label exists for any record"),
        "annotation_caveat": ("records are only partly covered by the scored mutation pool; a neighbour "
                              "with n_scored < n_mutations is not fully annotated"),
    }
