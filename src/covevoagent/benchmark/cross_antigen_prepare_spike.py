#!/usr/bin/env python
"""G45 R3 — prepare the BA.1 full-Spike DMS (NTD + RBD antibodies) for scoring.

Numbering (declared, verified): the escape tables' `site` is REFERENCE (Wuhan
YP_009724390.1) numbering, not the construct's own; verified by the fact that only
12% of rows match construct-sequential indexing. The reference is aligned to the
BA.1 construct with a global pairwise alignment and every row is mapped through the
alignment; rows whose reference site is deleted in the construct are dropped and
counted.
"""
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices
from covevoagent import paths

SD = paths.data_dir() / "benchmark/spike_dms"
OUT = paths.data_dir() / "prepared/g46_r3_spike.tsv"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
AB = {"NTD_5-7": "ba1_NTD_5-7_avg.csv", "LyCoV-1404": "ba1_LyCoV1404_avg.csv",
      "CC67.105": "ba1_CC67.105_avg.csv", "CC9.104": "ba1_CC9.104_avg.csv"}
REGION = {"NTD_5-7": "NTD", "LyCoV-1404": "RBD", "CC67.105": "other", "CC9.104": "other"}


def readfa(p):
    return "".join(l.strip() for l in open(p) if not l.startswith(">"))


def main():
    ref = readfa(SD / "wuhan_spike_YP_009724390.fasta")
    construct = readfa(SD / "ba1_protein.fasta")
    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -11
    al.extend_gap_score = -1
    al.mode = "global"
    aln = al.align(ref, construct)[0]
    # reference index (0-based) -> construct index (0-based) or None
    ref_to_con = {}
    ri = ci = 0
    a, b = str(aln[0]), str(aln[1])
    for x, y in zip(a, b):
        if x != "-" and y != "-":
            ref_to_con[ri] = ci
        if x != "-":
            ri += 1
        if y != "-":
            ci += 1
    region = {}
    for r in csv.DictReader(open(SD / "ba1_site_to_region.csv")):
        region[int(r["reference_site"])] = r["region"]

    rows, dropped = [], Counter()
    labels = {}
    for ab, f in AB.items():
        for r in csv.DictReader(open(SD / f)):
            key = (r["site"], r["wildtype"], r["mutant"])
            if r["wildtype"] not in AA20 or r["mutant"] not in AA20:
                dropped["non_canonical"] += 1
                continue
            if r["escape_mean"] in ("", "NA"):
                dropped["no_escape_value"] += 1
                continue
            labels.setdefault(key, {})[ab] = float(r["escape_mean"])
            labels[key]["_region"] = region.get(int(r["site"].rstrip("abc")) if r["site"][:-1].isdigit() else 0, "")
            labels[key]["_site"] = r["site"]

    for key, labs in labels.items():
        site_s, wt, mut = key
        if not site_s.isdigit():
            dropped["insertion_letter_site"] += 1
            continue
        s = int(site_s)
        if s - 1 not in ref_to_con:
            dropped["deleted_in_construct"] += 1
            continue
        idx = ref_to_con[s - 1]
        if construct[idx] != wt:
            dropped["wildtype_mismatch_after_alignment"] += 1
            continue
        rec = {"dataset": "r3_ba1_spike", "group": "BA1_spike",
               "backbone_id": "SARS-CoV-2_Omicron_BA1_spike",
               "backbone_sequence": construct, "position": idx + 1,
               "wt_aa": wt, "mut_aa": mut, "ref_site": s, "region": labs.get("_region", "")}
        for ab in AB:
            rec[ab] = labs.get(ab, "")
        rows.append(rec)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"[r3] rows={len(rows)} dropped={dict(dropped)} -> {OUT}")
    print(f"[r3] alignment identity={aln.score:.0f}; reference {len(ref)} aa -> construct {len(construct)} aa")
    print(f"[r3] regions: {Counter(r['region'] for r in rows)}")
    for ab in AB:
        n = sum(1 for r in rows if r[ab] != "")
        print(f"   {ab:12s} ({REGION[ab]:5s}) labelled rows={n}")


if __name__ == "__main__":
    main()
