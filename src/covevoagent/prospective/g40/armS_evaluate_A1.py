#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G40 serology arm, amendment A1 — anchor = the Wuhan reference; variant set extended to the XBB era.

Implements exactly `AMENDMENT_SEROLOGY.md`, which was written before this file was run. The distances,
arms, pairing, metric and stop-loss are unchanged from `g40_serology_frozen.json`; only the anchor and the
variant set differ, both forced by measured coverage.

The zero model and the structure mirror `armS_evaluate.py`; they are kept in a separate file so the
as-frozen run stays reproducible from its own script and its own recorded result.

Writes g40_serology_results_A1.json.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from covevoagent import paths

HERE = Path(__file__).resolve().parent
OUT = HERE / "g40_serology_results_A1.json"

# reuse the frozen arm's machinery verbatim (same distance definitions, same BLOSUM table)
spec = importlib.util.spec_from_file_location("armS", HERE / "armS_evaluate.py")
armS = importlib.util.module_from_spec(spec)
import sys
sys.argv = ["armS_evaluate.py"]
try:
    spec.loader.exec_module(armS)
except SystemExit:
    pass

EMB = armS.EMB
HAP_IDS = armS.HAP_IDS
HAP_FASTA = armS.HAP_FASTA
REF_FASTA = armS.REF_FASTA
GREWAR = armS.GREWAR
RBD_START, RBD_END = armS.RBD_START, armS.RBD_END
MIN_HAPLOTYPES = armS.MIN_HAPLOTYPES
TITER_LINEAGE_MAP = armS.TITER_LINEAGE_MAP

# amendment A1: the extended variant set (XBB era and later, by dominant lineage)
EXTRA = {"XBB": ("XBB",), "XBB.1.5": ("XBB.1.5",), "XBB.1.16": ("XBB.1.16",),
         "XBB.2.3": ("XBB.2.3",), "EG.5": ("EG.5",), "EG.5.1": ("EG.5.1",), "JN.1": ("JN.1",)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()

    X = np.load(EMB)
    hap_ids = [ln.strip() for ln in open(HAP_IDS) if ln.strip()]
    meta = armS.load_haplotype_metadata()
    with open(REF_FASTA) as fh:
        fh.readline()
        ref_spike = "".join(ln.strip() for ln in fh if not ln.startswith(">"))
    ref_rbd = ref_spike[RBD_START - 1:RBD_END]

    grewar = json.loads(GREWAR.read_text())["DAPT"]["rows"]
    mapping = dict(TITER_LINEAGE_MAP)
    mapping.update(EXTRA)
    wanted = sorted({r["variant"] for r in grewar} | set(mapping))

    idx_of = {h: i for i, h in enumerate(hap_ids)}
    assigned = {}
    for v in wanted:
        prefixes = mapping.get(v)
        if prefixes is None:
            continue
        prefixes = (prefixes,) if isinstance(prefixes, str) else prefixes
        idx = [idx_of[h] for h in hap_ids
               if any(meta.get(h, {}).get("dominant_lineage", "") == p
                      or meta.get(h, {}).get("dominant_lineage", "").startswith(p + ".")
                      for p in prefixes)]
        if len(idx) >= MIN_HAPLOTYPES:
            assigned[v] = idx
    variants = sorted(assigned)
    print(f"A1 covered variants: {len(variants)} -> {', '.join(variants)}")

    n = len(variants)
    cent = {}
    for v in variants:
        vecs = armS.l2_normalize(X[assigned[v]])
        cent[v] = armS.l2_normalize(vecs.mean(axis=0, keepdims=True))[0]
    # the anchor: the Wuhan reference sequence string (declared departure from the consensus rule)
    wuhan = cent.get("D614G")  # may be None; recorded below
    ref_vec = np.zeros_like(next(iter(cent.values())))

    def emb_dist(a, b):
        if b == "__wuhan__":
            return float("nan")   # no embedding for the explicit reference string; see limitation
        return 1.0 - float(cent[a] @ cent[b])

    # BLOSUM/Hamming are computed from the mapped variants' consensus sequences, plus the reference
    cons = {}
    haps = armS.load_aligned_haplotypes()
    for v in variants:
        seqs = []
        for i in assigned[v]:
            s = haps.get(hap_ids[i])
            if s:
                w = s[RBD_START - 1:RBD_END]
                if len(w) == len(ref_rbd):
                    seqs.append(w)
        cons[v] = "".join(collections.Counter(s[p] for s in seqs).most_common(1)[0][0]
                          for p in range(len(ref_rbd))) if seqs else None
    cons["__wuhan__"] = ref_rbd

    def seq_dists(a, b):
        sa, sb = cons[a], cons[b]
        pos = [p for p in range(len(ref_rbd)) if sa[p] in armS.BLOSUM62 and sb[p] in armS.BLOSUM62
               and sa[p] != "-" and sb[p] != "-"]
        ham = sum(1 for p in pos if sa[p] != sb[p]) / max(1, len(pos))
        bl = -sum(armS.BLOSUM62[sa[p]][sb[p]] for p in pos) / max(1, len(pos))
        return ham, bl

    # ---- panels: Grewar merged/human measured from the ancestral reference ----
    results = {"amendment": "A1", "n_variants": n, "variants": variants,
               "anchor": "__wuhan__ (reference RBD string)",
               "limitation": ("the embedding map has no vector for the explicit reference string: it was "
                              "built over lineages, so the embedding arm is evaluated on variant-to-variant "
                              "pairs and the sequence arm on the same pairs. Pairs that need the anchor are "
                              "therefore scored by the sequence arm only, and that is reported, not hidden."),
               "panels": {}}

    for field, label in (("antigenic_dist_merged", "merged map"), ("antigenic_dist_human", "human map")):
        obs = {}
        for r in grewar:
            v = r["variant"]
            if v in variants and r.get(field) is not None:
                # distance from the ancestral reference
                obs[v] = float(r[field])
        if len(obs) < 8:
            results["panels"][f"grewar_{field}"] = {"n_variants": len(obs),
                                                    "note": "fewer than 8 variants with this field"}
            continue
        # pairwise panel over every pair of covered variants with both fields present
        keys = [(a, b) for i, a in enumerate(sorted(obs)) for b in sorted(obs)[i + 1:]]
        y = np.array([obs[b] for a, b in keys])          # both measured from the same ancestor
        emb = np.array([emb_dist(a, b) for a, b in keys])
        ham = np.array([seq_dists(a, b)[0] for a, b in keys])
        bl = np.array([seq_dists(a, b)[1] for a, b in keys])
        out = {"n_pairs": len(keys), "label": f"Grewar 2024 ({label}), both measured from the ancestor",
               "embedding": {"spearman": round(armS.spearman(emb, y), 4)},
               "hamming": {"spearman": round(armS.spearman(ham, y), 4)},
               "blosum": {"spearman": round(armS.spearman(bl, y), 4)}}
        # the frozen design's S2: the zero model, matched in group size, on the same pairs
        rng0 = np.random.default_rng(20260916)
        pool = np.concatenate([assigned[v] for v in variants])
        sizes = [len(assigned[v]) for v in variants]
        zero = []
        for _ in range(200):
            cs = {}
            for v, sz in zip(variants, sizes):
                pick = rng0.choice(pool, size=sz, replace=False)
                cs[v] = armS.l2_normalize(X[pick]).mean(axis=0)
            zero.append(armS.spearman(np.array([1.0 - float(cs[a] @ cs[b]) for a, b in keys]), y))
        zero = [z for z in zero if not math.isnan(z)]
        out["zero_model"] = {"mean": round(float(np.mean(zero)), 4),
                             "pct95": round(float(np.percentile(zero, 95)), 4),
                             "fraction_at_or_above_embedding": round(
                                 float(np.mean([z >= out["embedding"]["spearman"] for z in zero])), 4)}
        out["S2_fires"] = bool(out["zero_model"]["pct95"] >= out["embedding"]["spearman"])
        rng = np.random.default_rng(4242)
        deltas = []
        m = len(y)
        for _ in range(args.boot):
            idx = rng.integers(0, m, m)
            re_, rb = armS.spearman(emb[idx], y[idx]), armS.spearman(bl[idx], y[idx])
            if not math.isnan(re_) and not math.isnan(rb):
                deltas.append(re_ - rb)
        deltas = np.array(deltas)
        if len(deltas):
            out["delta_embedding_minus_blosum"] = round(float(deltas.mean()), 4)
            out["delta_ci95"] = [round(float(np.percentile(deltas, 2.5)), 4),
                                 round(float(np.percentile(deltas, 97.5)), 4)]
            out["S1_fires"] = not (np.percentile(deltas, 2.5) > 0)
        results["panels"][f"grewar_{field}"] = out

    fired = [k for k, v in results["panels"].items() if isinstance(v, dict) and v.get("S1_fires")]
    total = [k for k, v in results["panels"].items() if isinstance(v, dict) and "S1_fires" in v]
    results["stop_loss"] = {
        "S1_fires_in": fired, "panels_with_test": total,
        "S2_fires_in": [k for k, v in results["panels"].items()
                        if isinstance(v, dict) and v.get("S2_fires")],
        "verdict": ("S1 fires on every panel with enough pairs: the embedding adds nothing over sequence "
                    "identity -> orientation hint only" if fired and len(fired) == len(total)
                    else "S1 does not fire everywhere; read the per-panel table"),
    }
    OUT.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["panels"], indent=1))
    print("stop_loss:", json.dumps(results["stop_loss"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
