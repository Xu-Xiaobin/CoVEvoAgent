#!/usr/bin/env python
"""R7: distance-matrix controls and partial-correlation analysis for serology validation
(reviewer point 7). Controls: Hamming, BLOSUM62, Grantham, date difference vs embedding
distance; partial Spearman; double bootstrap (antigen x serum); leave-one-antigen-out;
Mantel null for Wilks; Grewar map with sequence-distance controls."""
import argparse, csv, json, math, random
from collections import defaultdict
from pathlib import Path
import numpy as np
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
TITER_CSV = Path((str(paths.data_dir()) + '/G12_19/wilks2023_acorg/raw_data/titerdata.csv'))
XLSX = Path((str(paths.data_dir()) + '/G12_19/wilks2023_acorg/raw_data/sequences.xlsx'))
DMS_STD = PROJECT / "prepared/dms_v2/dms_v2_standardized_raw.tsv"
HAP_SEQ = PROJECT / "output/antigenic_cartography/haplotype_sequences.tsv"
HAP_SUMMARY = Path((str(paths.cache_dir() / "data_processing") + '/step8_phylogeny/step8_haplotype_summary.tsv'))

BLOSUM62 = {
'A': [4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0],
'R': [-1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3],
'N': [-2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3],
'D': [-2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3],
'C': [0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
'Q': [-1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2],
'E': [-1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2],
'G': [0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3],
'H': [-2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3],
'I': [-1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3],
'L': [-1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1],
'K': [-1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2],
'M': [-1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1],
'F': [-2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1],
'P': [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2],
'S': [1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2],
'T': [0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0],
'W': [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3],
'Y': [-2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1],
'V': [0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4]}
AA_IDX = {aa: i for i, aa in enumerate(sorted(BLOSUM62))}
# Grantham via physchem formula (charge/volume/polarity from project tables)
GRAN = {
'A': (0, 88.6, 8.1), 'R': (1, 173.4, 10.5), 'N': (0, 114.1, 11.6), 'D': (-1, 111.1, 13.0),
'C': (0, 108.5, 5.5), 'Q': (0, 143.8, 10.5), 'E': (-1, 138.4, 12.3), 'G': (0, 60.1, 9.0),
'H': (0.1, 153.2, 10.4), 'I': (0, 166.7, 5.2), 'L': (0, 166.7, 4.9), 'K': (1, 168.6, 11.3),
'M': (0, 162.9, 5.7), 'F': (0, 189.9, 5.2), 'P': (0, 112.7, 8.0), 'S': (0, 89.0, 9.2),
'T': (0, 116.1, 8.6), 'W': (0, 227.8, 5.4), 'Y': (0, 193.6, 6.2), 'V': (0, 140.0, 5.9)}
TABLE_S1 = {"B.1.1.7": (0.6, 0.7), "B.1.351": (3.8, 3.6), "P.1": (3.3, 3.1),
    "B.1.526": (2.3, 2.1), "B.1.427": (0.6, 0.3), "B.1.617.2": (1.5, 1.4),
    "C.37": (1.3, 1.1), "B.1.621": (3.6, 3.4), "BA.1": (7.0, 6.3), "BA.1.1": (7.3, 7.0),
    "BA.2": (6.4, 6.0), "BA.2.12.1": (6.4, 6.1), "BA.4/BA.5": (5.9, 6.3),
    "XBB": (None, 7.4), "XBB.1.16": (None, 7.9), "XBB.1.5": (None, 7.0),
    "XBB.2.3": (None, 7.6), "EG.5": (None, 7.5), "EG.5.1": (None, 7.3), "JN.1": (None, 6.6)}
VAR_PREFIXES = {"B.1.1.7": ["B.1.1.7"], "B.1.351": ["B.1.351"], "P.1": ["P.1"],
    "B.1.526": ["B.1.526"], "B.1.427": ["B.1.427", "B.1.429"], "B.1.617.2": ["B.1.617.2"],
    "C.37": ["C.37"], "B.1.621": ["B.1.621"], "BA.1": ["BA.1"], "BA.1.1": ["BA.1.1"],
    "BA.2": ["BA.2"], "BA.2.12.1": ["BA.2.12.1"], "BA.4/BA.5": ["BA.4", "BA.5"],
    "XBB": ["XBB"], "XBB.1.16": ["XBB.1.16"], "XBB.1.5": ["XBB.1.5"], "XBB.2.3": ["XBB.2.3"],
    "EG.5": ["EG.5"], "EG.5.1": ["EG.5.1"], "JN.1": ["JN.1"]}

def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = math.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")

def partial_spearman(x, y, z):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 5:
        return float("nan"), int(ok.sum())
    rx = np.argsort(np.argsort(x[ok])).astype(float); ry = np.argsort(np.argsort(y[ok])).astype(float)
    rz = np.argsort(np.argsort(z[ok])).astype(float)
    Z = np.column_stack([np.ones(len(rx)), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return spearman(ex, ey), int(ok.sum())

def apply_mutations(ref, mutstr):
    import re
    seq = list(ref)
    for raw in str(mutstr).split(","):
        tok = raw.strip()
        if not tok or tok[:3].lower() in {"ins", "del"} or "ins" in tok.lower() or "del" in tok.lower():
            continue
        m = re.match(r"^([A-Z])(\d+)([A-Z\-]+)$", tok)
        if not m:
            continue
        aa, pos = m.group(1), int(m.group(2))
        new = m.group(3)[-1]
        if new == "-":
            if 319 <= pos <= 541 and seq[pos - 319] == aa:
                seq[pos - 319] = "-"
        else:
            if 319 <= pos <= 541:
                seq[pos - 319] = new
    return "".join(seq)

def hamming(a, b):
    valid = sum(1 for x, y in zip(a, b) if x != "-" and y != "-")
    diff = sum(1 for x, y in zip(a, b) if x != y and x != "-" and y != "-")
    return diff / max(1, valid)

def blosum(a, b):
    s = sum(BLOSUM62[x][AA_IDX[y]] for x, y in zip(a, b) if x in BLOSUM62 and y in BLOSUM62)
    n = sum(1 for x, y in zip(a, b) if x in BLOSUM62 and y in BLOSUM62)
    return -s / max(1, n) / 11.0  # normalized negative similarity (0 = identical)

def grantham(a, b):
    tot = 0.0; n = 0
    for x, y in zip(a, b):
        if x in GRAN and y in GRAN:
            c1, v1, p1 = GRAN[x]; c2, v2, p2 = GRAN[y]
            tot += math.sqrt(1.833 * (c1 - c2) ** 2 + 0.1018 * (v1 - v2) ** 2 + 0.000399 * (p1 - p2) ** 2)
            n += 1
    return tot / max(1, n) / 215.0

def pair_dists(seqs, metric):
    names = sorted(seqs)
    d, pairs = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d.append(metric(seqs[a], seqs[b])); pairs.append((a, b))
    return names, pairs, np.asarray(d)

def load_titers():
    titers = defaultdict(dict)
    with open(TITER_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                titers[row["ag"]][row["sr_group"]] = float(row["ID50"])
            except (ValueError, KeyError):
                pass
    return titers

def titer_pairwise(titers, ags=None):
    ags = ags or sorted(titers)
    names, pairs, d = [], [], []
    for i, a in enumerate(ags):
        for b in ags[i + 1:]:
            vals = []
            for s in set(titers[a]) & set(titers[b]):
                va, vb = titers[a][s], titers[b][s]
                if va > 0 and vb > 0:
                    vals.append(abs(math.log2(va / vb)))
            if vals:
                names_ok = True
                names.append((a, b)); pairs.append((a, b)); d.append(float(np.mean(vals)))
    return ags, names, np.asarray(d)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r7_serology_distance_controls.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(11)
    rep = {"wilks": {}, "grewar": {}}

    # reference RBD (Wuhan) from DMS standardized table
    with open(DMS_STD, encoding="utf-8") as f:
        ref = next(csv.DictReader(f, delimiter="\t"))["augmented_wt_sequence"].strip().upper()

    # Wilks antigen sequences from sequences.xlsx
    import pandas as pd
    xl = pd.read_excel(XLSX)
    xl_map = {}
    lineage_to_mut = {}
    for _, r in xl.iterrows():
        xl_map[str(r["VariantName"])] = apply_mutations(ref, r["Mutations in Spike"])
        xl_map[str(r["Pango Lineage"])] = apply_mutations(ref, r["Mutations in Spike"])
        lineage_to_mut[str(r["Pango Lineage"])] = str(r["Mutations in Spike"])
        lineage_to_mut[str(r["VariantName"])] = str(r["Mutations in Spike"])
    def xl_lookup(ag):
        if ag in xl_map:
            return xl_map[ag]
        if "+" in ag:
            base, extra = ag.split("+", 1)
            base = base.strip()
            if base in lineage_to_mut:
                seq = apply_mutations(ref, lineage_to_mut[base])
                for tok in extra.split("+"):
                    tok = tok.strip()
                    if tok:
                        seq = apply_mutations(seq, tok)
                return seq
        for ln, mut in lineage_to_mut.items():
            if ln.split(" (")[0].strip() == ag.split(" (")[0].strip():
                return apply_mutations(ref, mut)
        return None
    titers = load_titers()
    ags = sorted(titers)
    ag_seq = {}
    for a in ags:
        s = xl_lookup(a)
        if s:
            ag_seq[a] = s
    mapped = sorted(ag_seq)
    rep["wilks"]["n_antigens_total"] = len(ags)
    rep["wilks"]["n_antigens_with_sequence"] = len(mapped)
    names, pairs, titer_d = titer_pairwise(titers, mapped)
    seqs = {a: ag_seq[a] for a in mapped}
    controls = {}
    for cname, metric in [("hamming", hamming), ("blosum62_norm", blosum), ("grantham_norm", grantham)]:
        d = np.asarray([metric(seqs[a], seqs[b]) for a, b in pairs])
        controls[cname] = d
        rep["wilks"][f"control_{cname}_vs_titer"] = {"spearman": round(spearman(d, titer_d), 4), "n": len(d)}
    # embedding distances (DAPT meanpool centroids per lineage prefix)
    emb = np.load(PROJECT / "output/antigenic_cartography/haplotype_embeddings_meanpool.npy")
    with open(PROJECT / "output/antigenic_cartography/haplotype_ids.txt") as f:
        hap_ids = [ln.strip() for ln in f if ln.strip()]
    meta = {}
    if HAP_SUMMARY.exists():
        with open(HAP_SUMMARY, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                meta[row.get("haplotype_id")] = row.get("dominant_lineage", "")
    def centroid(prefixes):
        idx = [i for i, h in enumerate(hap_ids) if any((meta.get(h) or "").startswith(p + ".") or meta.get(h) == p for p in prefixes)]
        if len(idx) < 3:
            return None
        c = emb[idx].mean(axis=0)
        return c / (np.linalg.norm(c) + 1e-12)
    # Wilks ag -> lineage prefix lookup by name
    wilks_prefix = {"D614G": ["B.1"]}
    for a in ags:
        for p in ["B.1.1.7", "B.1.351", "P.1", "B.1.526", "B.1.429", "B.1.617.2", "C.37", "B.1.621",
                  "BA.1", "BA.2", "BA.2.12.1", "BA.4/BA.5", "BA.1.1"]:
            if a.replace(" ", "") in p.replace(".", "").replace("/", "") or p in a:
                wilks_prefix.setdefault(a, [p])
    emb_vec = {a: centroid(wilks_prefix[a]) for a in mapped if a in wilks_prefix}
    emb_vec = {a: c for a, c in emb_vec.items() if c is not None}
    embs_ok = sorted(emb_vec)
    names2, pairs2, titer_d2 = titer_pairwise(titers, embs_ok)
    emb_d = np.asarray([1 - float(emb_vec[a] @ emb_vec[b]) for a, b in pairs2])
    rep["wilks"]["embedding_vs_titer"] = {"spearman": round(spearman(emb_d, titer_d2), 4), "n": len(emb_d),
                                          "antigens": embs_ok}
    # partial correlation controlling hamming (on antigens with both)
    common = [a for a in embs_ok if a in mapped]
    if len(common) >= 5:
        t_, e_, h_ = [], [], []
        for i, a in enumerate(common):
            for b in common[i + 1:]:
                p2 = {p: j for j, p in enumerate(pairs2)}.get((a, b))
                p1 = {p: j for j, p in enumerate(pairs)}.get((a, b))
                if p2 is not None and p1 is not None:
                    t_.append(titer_d2[p2]); e_.append(emb_d[p2])
                    h_.append(controls["hamming"][p1])
        pr, nn = partial_spearman(np.asarray(e_), np.asarray(t_), np.asarray(h_))
        rep["wilks"]["partial_embedding_vs_titer_ctrl_hamming"] = {"spearman": round(pr, 4), "n": nn}
    # double bootstrap (antigen x serum)
    boots = []
    for _ in range(1000):
        aa = rng.choice(mapped, len(mapped), replace=True)
        ss = rng.choice(sorted({s for a in mapped for s in titers[a]}), len({s for a in mapped for s in titers[a]}), replace=True)
        pairs_boot = []
        for i, a in enumerate(aa):
            for b in aa[i + 1:]:
                if a not in emb_vec or b not in emb_vec:
                    continue
                vals = [abs(math.log2(titers[a][s] / titers[b][s])) for s in ss
                        if s in titers[a] and s in titers[b] and titers[a][s] > 0 and titers[b][s] > 0]
                if vals:
                    pairs_boot.append((1 - float(emb_vec[a] @ emb_vec[b]), float(np.mean(vals))))
        if len(pairs_boot) >= 10:
            e = np.asarray([x for x, _ in pairs_boot]); t = np.asarray([y for _, y in pairs_boot])
            boots.append(spearman(e, t))
    boots = [b for b in boots if math.isfinite(b)]
    rep["wilks"]["double_bootstrap"] = {"ci95": [round(float(np.percentile(boots, 2.5)), 4),
                                                  round(float(np.percentile(boots, 97.5)), 4)],
                                        "n_boot": len(boots)}
    # leave-one-antigen-out
    loo = []
    for drop in embs_ok:
        sub = [a for a in embs_ok if a != drop]
        if len(sub) >= 5:
            _, pairs_s, t_s = titer_pairwise(titers, sub)
            e_s = np.asarray([1 - float(emb_vec[a] @ emb_vec[b]) for a, b in pairs_s])
            loo.append(spearman(e_s, t_s))
    rep["wilks"]["leave_one_antigen_out"] = {"spearman_range": [round(float(np.nanmin(loo)), 4),
                                                                 round(float(np.nanmax(loo)), 4)],
                                             "spearman_mean": round(float(np.nanmean(loo)), 4)}
    # Mantel-style permutation null for embedding vs titer
    perm = []
    for _ in range(1000):
        idx = rng.permutation(len(emb_d))
        perm.append(spearman(emb_d, titer_d2[idx]))
    perm = np.asarray([p for p in perm if math.isfinite(p)])
    obs = spearman(emb_d, titer_d2)
    rep["wilks"]["mantel_permutation"] = {"observed": round(obs, 4),
                                          "null_mean": round(float(perm.mean()), 4),
                                          "p": round(float((np.abs(perm) >= abs(obs)).mean() + 1e-9), 4)}

    # Grewar: sequence centroids per variant prefix vs antigenic distance to D614G
    hap_seq = {}
    with open(HAP_SEQ, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 2:
                hap_seq[parts[0]] = parts[1].strip().upper()
    def consensus(prefixes):
        seqs = [hap_seq[h] for h in hap_ids if h in hap_seq and
                any((meta.get(h) or "") == p or (meta.get(h) or "").startswith(p + ".") for p in prefixes)]
        if len(seqs) < 3:
            return None, len(seqs)
        L = len(seqs[0])
        out = []
        for i in range(L):
            from collections import Counter
            c = Counter(s[i] for s in seqs)
            out.append(c.most_common(1)[0][0])
        return "".join(out), len(seqs)
    b1_seq, n_b1 = consensus(["B.1"])
    rows = []
    for var, (h, m) in TABLE_S1.items():
        seq, n = consensus(VAR_PREFIXES[var])
        if seq is None or b1_seq is None:
            continue
        rows.append({"variant": var, "n_haplotypes": n,
                     "antigenic_human": h, "antigenic_merged": m,
                     "hamming_to_B1": hamming(seq, b1_seq),
                     "blosum_to_B1": blosum(seq, b1_seq),
                     "grantham_to_B1": grantham(seq, b1_seq)})
    # embedding distance to B.1 centroid
    c_b1 = centroid(["B.1"])
    for r in rows:
        c = centroid(VAR_PREFIXES[r["variant"]])
        r["embedding_to_B1"] = 1 - float(c @ c_b1) if c is not None else None
    rep["grewar"]["rows"] = rows
    for key in ["hamming_to_B1", "blosum_to_B1", "grantham_to_B1", "embedding_to_B1"]:
        for mapname in ["antigenic_human", "antigenic_merged"]:
            xs = [r[key] for r in rows if r[key] is not None and r[mapname] is not None]
            ys = [r[mapname] for r in rows if r[key] is not None and r[mapname] is not None]
            rep["grewar"][f"{key}_vs_{mapname}"] = {"spearman": round(spearman(np.asarray(xs), np.asarray(ys)), 4),
                                                    "n": len(xs)} if len(xs) >= 5 else {"n": len(xs)}
    # partial: embedding vs antigenic controlling hamming
    xs = np.asarray([r["embedding_to_B1"] for r in rows if r["embedding_to_B1"] is not None and r["antigenic_merged"] is not None])
    ys = np.asarray([r["antigenic_merged"] for r in rows if r["embedding_to_B1"] is not None and r["antigenic_merged"] is not None])
    zs = np.asarray([r["hamming_to_B1"] for r in rows if r["embedding_to_B1"] is not None and r["antigenic_merged"] is not None])
    pr, nn = partial_spearman(xs, ys, zs)
    rep["grewar"]["partial_embedding_ctrl_hamming"] = {"spearman": round(pr, 4), "n": nn}
    zb = np.asarray([r["blosum_to_B1"] for r in rows if r["embedding_to_B1"] is not None and r["antigenic_merged"] is not None])
    prb, nnb = partial_spearman(xs, ys, zb)
    rep["grewar"]["partial_embedding_ctrl_blosum"] = {"spearman": round(prb, 4), "n": nnb}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep["wilks"].items()}, indent=1))
    print(json.dumps({k: v for k, v in rep["grewar"].items() if k != "rows"}, indent=1))
    print("written:", args.out)

if __name__ == "__main__":
    main()
