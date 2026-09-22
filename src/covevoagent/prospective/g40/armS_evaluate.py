#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G40 serology arm — the explicit-output test: embedding distance vs a sequence control, on the same pairs.

Reads the frozen design (`g40_serology_frozen.json`), builds four distance matrices over the variants the
serum panels define — embedding, Hamming, BLOSUM62, and a zero model — and asks whether the embedding
carries anything beyond sequence identity. Everything is paired, so the CI is on the difference.

Usage:  python armS_evaluate.py [--boot 4000]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
sys_path = REPO / "esm_ft/esm_rbd_dapt/scripts"
import sys

from covevoagent.serology.build_antigenic_map import TITER_LINEAGE_MAP, load_haplotype_metadata, l2_normalize  # noqa: E402

FROZEN = HERE / "g40_serology_frozen.json"
OUT = HERE / "g40_serology_results.json"
EMB = paths.output_dir() / "antigenic_cartography/haplotype_embeddings_meanpool.npy"
HAP_IDS = paths.output_dir() / "antigenic_cartography/haplotype_ids.txt"
HAP_FASTA = paths.cache_dir() / "data_processing/step8_phylogeny/step8_spike_haplotypes_aligned.fasta"
REF_FASTA = paths.output_dir() / "surveillance_loop/reference_spike.fasta"
WILKS = paths.data_dir() / "G12_19/wilks2023_acorg/raw_data/titerdata.csv"
GREWAR = paths.output_dir() / "antigenic_cartography_v2/g23_p2_titers.json"
RBD_START, RBD_END = 319, 541
MIN_HAPLOTYPES = 5

BLOSUM62 = {}
_RAW = """A 4 -1 -2 -2  0 -2 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0 -4
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1 -4
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1 -4
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1 -4
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2 -4
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1 -4
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1 -4
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1 -4
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1 -4
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1 -4
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1 -4
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1 -4
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1 -4
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2 -4
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0 -4
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0 -4
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2 -4
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1 -4
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1 -4
B -2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1 -4
Z -1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
X  0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1 -4
* -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1"""
_LETTERS = "ARNDCQEGHILKMFPSTWYVBZX*"
for row in _RAW.strip().splitlines():
    parts = row.split()
    BLOSUM62[parts[0]] = dict(zip(_LETTERS, (int(x) for x in parts[1:])))


def rankdata(a):
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    out = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        out[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty(len(a), float)
    r[order] = out
    return r


def ready(a):
    r = rankdata(np.asarray(a, float))
    r = r - r.mean()
    n = np.linalg.norm(r)
    return r / n if n > 0 else np.full_like(r, np.nan)


def spearman(x, y):
    rx, ry = ready(x), ready(y)
    if np.isnan(rx).any() or np.isnan(ry).any():
        return float("nan")
    return float(np.dot(rx, ry))


def load_aligned_haplotypes() -> dict:
    out, cur, parts = {}, None, []
    with open(HAP_FASTA) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    out[cur] = "".join(parts)
                cur = line[1:].split()[0]
                parts = []
            else:
                parts.append(line.strip())
        if cur:
            out[cur] = "".join(parts)
    return out


def wilks_pair_distances(antigens):
    """Mean |log2 ID50 difference| across sera that measured both antigens (the G23 P3 convention)."""
    by_group = collections.defaultdict(lambda: collections.defaultdict(dict))
    with open(WILKS) as fh:
        for row in csv.DictReader(fh):
            try:
                v = float(row["ID50"])
            except (TypeError, ValueError):
                continue
            by_group[row["sr_group"]][row["SampleID"]][row["ag"]] = math.log2(v)
    dist = {}
    for a_i, a in enumerate(antigens):
        for b in antigens[a_i + 1:]:
            diffs = []
            for serum in by_group.values():
                for sample in serum.values():
                    if a in sample and b in sample:
                        diffs.append(abs(sample[a] - sample[b]))
            if diffs:
                dist[(a, b)] = sum(diffs) / len(diffs)
    return dist


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()

    frozen = json.loads(FROZEN.read_text())
    X = np.load(EMB)
    hap_ids = [ln.strip() for ln in open(HAP_IDS) if ln.strip()]
    meta = load_haplotype_metadata()
    haps = load_aligned_haplotypes()
    with open(REF_FASTA) as fh:
        fh.readline()
        ref_spike = "".join(ln.strip() for ln in fh if not ln.startswith(">"))
    ref_rbd = ref_spike[RBD_START - 1:RBD_END]

    # variants to cover: those the panels define
    grewar = json.loads(GREWAR.read_text())["DAPT"]["rows"]
    grewar_variants = [r["variant"] for r in grewar]
    wilks_ags = set()
    with open(WILKS) as fh:
        for row in csv.DictReader(fh):
            wilks_ags.add(row["ag"])
    wanted = sorted(set(grewar_variants) | {a for a in wilks_ags if a in TITER_LINEAGE_MAP})

    idx_of_hap = {h: i for i, h in enumerate(hap_ids)}
    assigned = {}
    for v in wanted:
        prefix = TITER_LINEAGE_MAP.get(v)
        if prefix is None:
            continue
        prefixes = (prefix,) if isinstance(prefix, str) else prefix
        idx = []
        for h in hap_ids:
            ln = meta.get(h, {}).get("dominant_lineage", "")
            if any(ln == p or ln.startswith(p + ".") for p in prefixes):
                idx.append(idx_of_hap[h])
        if len(idx) >= MIN_HAPLOTYPES:
            assigned[v] = idx
    variants = sorted(assigned)
    print(f"variants covered: {len(variants)} of {len(wanted)} requested")
    print("  ", ", ".join(variants))

    # ---- the four matrices, all over the same variants ----
    def rbd_of(h):
        s = haps.get(h)
        if s is None:
            return None
        w = s[RBD_START - 1:RBD_END]
        return w if len(w) == len(ref_rbd) else None

    cent, cons = {}, {}
    for v in variants:
        vecs = l2_normalize(X[assigned[v]])
        c = l2_normalize(vecs.mean(axis=0, keepdims=True))[0]
        cent[v] = c
        seqs = [rbd_of(hap_ids[i]) for i in assigned[v]]
        seqs = [s for s in seqs if s]
        cons[v] = "".join(collections.Counter(s[p] for s in seqs).most_common(1)[0][0]
                          for p in range(len(ref_rbd)))
    n = len(variants)
    D = {k: np.zeros((n, n)) for k in ("embedding", "hamming", "blosum")}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = variants[i], variants[j]
            e = 1.0 - float(cent[a] @ cent[b])
            sa, sb = cons[a], cons[b]
            pos = [p for p in range(len(ref_rbd)) if sa[p] in BLOSUM62 and sb[p] in BLOSUM62
                   and sa[p] != "-" and sb[p] != "-"]
            ham = sum(1 for p in pos if sa[p] != sb[p]) / max(1, len(pos))
            bl = -sum(BLOSUM62[sa[p]][sb[p]] for p in pos) / max(1, len(pos))
            for k, val in (("embedding", e), ("hamming", ham), ("blosum", bl)):
                D[k][i, j] = D[k][j, i] = val

    # ---- zero model: random pairs of haplotype centroids matched in group size ----
    rng = np.random.default_rng(20260916)
    pool = np.concatenate([assigned[v] for v in variants])
    sizes = [len(assigned[v]) for v in variants]
    zero = []
    for _ in range(200):
        cs = []
        for s in sizes:
            pick = rng.choice(pool, size=s, replace=False)
            cs.append(l2_normalize(X[pick]).mean(axis=0))
        M = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                M[i, j] = M[j, i] = 1.0 - float(cs[i] @ cs[j])
        zero.append(M)

    def pairs(M, keys_ok):
        vals, rows, cols = [], [], []
        for i in range(n):
            for j in range(i + 1, n):
                if (variants[i], variants[j]) in keys_ok:
                    vals.append(M[i, j])
                    rows.append(i)
                    cols.append(j)
        return np.array(vals), rows, cols

    # ---- Wilks panel: titer distance over the antigen pairs Wilks measured ----
    wilks_dist = wilks_pair_distances(wanted)
    w_keys = set(wilks_dist)
    results = {"prereg_version": frozen["prereg_version"], "n_variants": n,
               "variants": variants, "panels": {}}

    def panel(name, observed: dict, label):
        # both members of a pair must be in the covered variant set, or the pair is dropped and counted
        keys = {k for k in observed if k[0] in variants and k[1] in variants}
        dropped_pairs = len(observed) - len(keys)
        if len(keys) < 10:
            results["panels"][name] = {"n_pairs": len(keys), "note": "fewer than 10 pairs"}
            return
        y = np.array([observed[k] for k in sorted(keys)])
        out = {"n_pairs": len(keys), "label": label,
               "pairs_dropped_variant_uncovered": dropped_pairs}
        emb_v = None
        for k in ("embedding", "hamming", "blosum"):
            xs = []
            for key in sorted(keys):
                i, j = variants.index(key[0]), variants.index(key[1])
                xs.append(D[k][i, j])
            xs = np.array(xs)
            out[k] = {"spearman": round(spearman(xs, y), 4)}
            if k == "embedding":
                emb_v = xs
        zs = []
        for M in zero:
            zs.append(spearman(np.array([M[variants.index(a), variants.index(b)] for a, b in sorted(keys)]), y))
        zs = [z for z in zs if not math.isnan(z)]
        out["zero_model"] = {"mean": round(float(np.mean(zs)), 4),
                             "pct95": round(float(np.percentile(zs, 95)), 4)}
        # paired bootstrap on the primary delta
        bl_v = np.array([D["blosum"][variants.index(a), variants.index(b)] for a, b in sorted(keys)])
        rng2 = np.random.default_rng(4242)
        deltas = []
        m = len(y)
        for _ in range(args.boot):
            idx = rng2.integers(0, m, m)
            re_, rb = spearman(emb_v[idx], y[idx]), spearman(bl_v[idx], y[idx])
            if not math.isnan(re_) and not math.isnan(rb):
                deltas.append(re_ - rb)
        deltas = np.array(deltas)
        if len(deltas):
            out["delta_embedding_minus_blosum"] = round(float(deltas.mean()), 4)
            out["delta_ci95"] = [round(float(np.percentile(deltas, 2.5)), 4),
                                 round(float(np.percentile(deltas, 97.5)), 4)]
            out["S1_fires"] = not (np.percentile(deltas, 2.5) > 0)
        results["panels"][name] = out

    # Grewar: published distances from D614G
    for field, label in (("antigenic_dist_human", "human map"), ("antigenic_dist_merged", "merged map")):
        obs = {}
        base = variants.index("D614G") if "D614G" in variants else None
        if base is None:
            results["panels"][f"grewar_{field}"] = {"note": "D614G not in the covered variant set"}
            continue
        for r in grewar:
            if r["variant"] in variants and r["variant"] != "D614G" and r.get(field) is not None:
                obs[("D614G", r["variant"])] = float(r[field])
        panel(f"grewar_{label.replace(' ', '_')}", obs, label)

    panel("wilks2023", wilks_dist, "Wilks ID50 titer distance")

    fired = [k for k, v in results["panels"].items() if isinstance(v, dict) and v.get("S1_fires")]
    results["stop_loss"] = {
        "S1_fires_in": fired,
        "verdict": ("S1 fires on every panel with enough pairs: the embedding adds nothing over sequence "
                    "identity, so the output is downgraded to a documented orientation hint"
                    if fired and len(fired) == len([v for v in results["panels"].values() if "S1_fires" in v])
                    else "S1 does not fire everywhere; read the per-panel table before claiming anything"),
    }
    OUT.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["panels"], indent=1))
    print("stop_loss:", json.dumps(results["stop_loss"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
