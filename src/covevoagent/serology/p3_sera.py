#!/usr/bin/env python
"""G23 P3 — serum-group stratified validation.

Answers "does averaging across serum groups hide heterogeneity?" by
re-running the Wilks-2023 titer validation (G12 protocol) per sr_group:
for each serum group with enough coverage, build the titer distance matrix
from that group's samples only and correlate with the DAPT embedding
distances (same 11 matched antigens).

Outputs -> output/antigenic_cartography_v2/g23_p3_sera.json
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.serology.build_antigenic_map import (  # noqa: E402
    TITER_LINEAGE_MAP, load_haplotype_metadata, l2_normalize, mantel_test,
)

TITER_CSV = Path((str(paths.data_dir()) + '/G12_19/wilks2023_acorg/raw_data/titerdata.csv'))
OUT = ROOT / "output/antigenic_cartography_v2"
MIN_PAIRS = 10      # min antigen pairs for a group to be reported
MIN_SERA = 2        # min sera in a group


def main():
    # reload with sample id
    by_group = defaultdict(lambda: defaultdict(dict))  # group -> sample -> {ag: log2}
    with open(TITER_CSV) as fh:
        for row in csv.DictReader(fh):
            try:
                v = float(row["ID50"])
            except (TypeError, ValueError):
                continue
            by_group[row["sr_group"]][row["SampleID"]][row["ag"]] = np.log2(v)

    X = np.load(ROOT / "output/antigenic_cartography/haplotype_embeddings_meanpool.npy")
    with open(ROOT / "output/antigenic_cartography/haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    meta = load_haplotype_metadata()

    # matched antigens -> embedding distance matrix (same as G12)
    antigens_all, _ = None, None
    matched = []
    # replicate G12 matching
    antigens = sorted({ag for grp in by_group.values() for s in grp.values() for ag in s})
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
    n = len(matched)
    emb = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            c1 = l2_normalize(X[matched[i][1]].mean(axis=0, keepdims=True))[0]
            c2 = l2_normalize(X[matched[j][1]].mean(axis=0, keepdims=True))[0]
            emb[i, j] = emb[j, i] = 1.0 - float(c1 @ c2)
    matched_ags = [ag for ag, _ in matched]
    print(f"matched antigens: {len(matched)} {matched_ags}")

    results = {}
    for grp, sera_map in sorted(by_group.items()):
        if len(sera_map) < MIN_SERA:
            continue
        # per-antigen mean log2 titer within this group
        ag_log2 = defaultdict(list)
        for s in sera_map.values():
            for ag, v in s.items():
                ag_log2[ag].append(v)
        present = [ag for ag in matched_ags if len(ag_log2[ag]) >= MIN_SERA]
        if len(present) < 4:
            continue
        sub_idx = [matched_ags.index(ag) for ag in present]
        # titer distance: mean |Δ| across sera (only sera with both)
        dist = np.zeros((len(present), len(present)))
        npr = np.zeros((len(present), len(present)), dtype=int)
        for s in sera_map.values():
            for i, a in enumerate(present):
                for j in range(i + 1, len(present)):
                    b = present[j]
                    if a in s and b in s:
                        dist[i, j] += abs(s[a] - s[b])
                        dist[j, i] += abs(s[a] - s[b])
                        npr[i, j] += 1
                        npr[j, i] += 1
        with np.errstate(invalid="ignore"):
            dist = np.where(npr > 0, dist / np.maximum(npr, 1), np.nan)
        emb_sub = emb[np.ix_(sub_idx, sub_idx)]
        rho, p, nv = mantel_test(dist, emb_sub, n_perm=2000)
        # also plain spearman on available pairs
        iu = np.triu_indices(len(present), k=1)
        valid = ~(np.isnan(dist[iu]) | np.isnan(emb_sub[iu]))
        rho_sp, p_sp = (spearmanr(dist[iu][valid], emb_sub[iu][valid])
                        if valid.sum() >= 6 else (float("nan"), float("nan")))
        results[grp] = {
            "n_sera": len(sera_map), "n_antigens": len(present),
            "n_pairs": int(nv), "spearman_mantel": float(rho), "mantel_p": float(p),
            "spearman_plain": float(rho_sp), "plain_p": float(p_sp) if not np.isnan(p_sp) else None,
        }
        flag = "SIG" if p < 0.05 else "n.s."
        print(f"  {grp:24s} sera={len(sera_map):4d} ag={len(present):2d} pairs={nv:3d} "
              f"mantel ρ={rho:.3f} (p={p:.3g}) {flag} | plain ρ={rho_sp:.3f}")

    sig = [k for k, v in results.items() if v["mantel_p"] < 0.05]
    summary = {
        "n_groups_reported": len(results),
        "n_groups_significant": len(sig),
        "significant_groups": sig,
        "mantel_rho_range": [min(v["spearman_mantel"] for v in results.values()),
                             max(v["spearman_mantel"] for v in results.values())]
        if results else None,
    }
    print("\nsummary:", summary)
    results["_summary"] = summary
    with open(OUT / "g23_p3_sera.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("saved ->", OUT / "g23_p3_sera.json")


if __name__ == "__main__":
    main()
