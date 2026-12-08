#!/usr/bin/env python
"""G45 R5 — prepare the sarbecovirus homolog scan for site-PLLR scoring.

Numbering (declared, verified): the upstream table's `position` is SARS-CoV-2 RBD
numbering (RBD construct = 331-528); the residue is verified against the backbone's
own sequence at the ALIGNMENT COLUMN of that SARS-CoV-2 position, then converted to
a 1-based index into the backbone's ungapped sequence. 1,660/1,680 triples verify;
the 20 exceptions are all AncClade2_MAP position 486 (deletion-bearing ancestor,
table wildtype G vs alignment N) and are dropped and counted.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from covevoagent import paths

SRC = paths.data_dir() / "benchmark/sarbecovirus/homolog_mut_variant_scores.csv"
ALN = paths.data_dir() / "benchmark/sarbecovirus/homolog_RBD_aa_aligned.fasta"
ANC = paths.data_dir() / "benchmark/sarbecovirus/asr_ancestors_unique.fasta"
OUT = paths.data_dir() / "prepared/g46_r5_sarbeco.tsv"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
ORTHO = ["huACE2", "cvACE2", "pgACE2", "mACE2", "RaACE2.787", "RaACE2.9479",
         "RsACE2.3364", "RsACE2.1434", "RpACE2"]
ALIAS = {"SARS-CoV-2": "SARS-CoV-2_MN908947", "RaTG13": "RaTG13_MN996532",
         "GD-Pangolin": "Pangolin_GD-consensus_Lam2020",
         "SARS-CoV-1_Urbani_HP03L": "SARS-CoV-1_Urbani_HP03L_AY278741",
         "SARS-CoV-1_PC4-137_PC04": "SARS-CoV-1_PC4-137_PC04_AY627045",
         "BM48-31": "BM48-31_NC014470", "BtKY72": "BtKY72_KY352407",
         "Rs7327": "Rs7327_KY417151"}


def readfa(p):
    seqs, name, buf = {}, None, []
    for line in open(p):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(buf)
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def main():
    aln, anc = readfa(ALN), readfa(ANC)
    rows = list(csv.DictReader(open(SRC)))
    targets = sorted({r["target"] for r in rows})
    back = {t: (aln[ALIAS[t]] if t in ALIAS else anc[t]) for t in targets}
    ref = aln["SARS-CoV-2_MN908947"]
    col_of, i = {}, 0
    for c, ch in enumerate(ref):
        if ch != "-":
            col_of[i] = c
            i += 1
    assert len(ref.replace("-", "")) == 201, len(ref.replace("-", ""))  # 331-531 RBD window

    def identity_vs_sars2(seq):
        pairs = [(a, b) for a, b in zip(ref, seq) if a != "-" and b != "-"]
        return sum(a == b for a, b in pairs) / len(pairs)

    ung = {t: s.replace("-", "") for t, s in back.items()}
    pct_id = {t: round(identity_vs_sars2(back[t]) * 100, 1) for t in targets}
    out, dropped = [], Counter()
    for r in rows:
        t, p, wt, mut = r["target"], int(r["position"]), r["wildtype"], r["mutant"]
        u = p - 331
        if u not in col_of:
            dropped["position_outside_construct"] += 1
            continue
        c = col_of[u]
        idx = sum(1 for ch in back[t][:c] if ch != "-")
        seq = ung[t]
        if idx >= len(seq) or seq[idx] != wt:
            dropped[f"wildtype_mismatch:{t}:{p}"] += 1
            continue
        if mut not in AA20:
            dropped["non_canonical_mut"] += 1
            continue
        rec = {"dataset": "r5_sarbeco", "group": t, "backbone_id": t,
               "backbone_sequence": seq, "position": idx + 1,
               "wt_aa": wt, "mut_aa": mut, "sars2_position": p,
               "pct_id_sars2": pct_id[t],
               "group_ancestral": "ancestral" if t.startswith("Anc") else "extant"}
        for k in ORTHO + ["expression"] + [f"{o}_delta" for o in ORTHO] + \
                 ["expression_delta", "huACE2_delta_ancSarb", "huACE2_delta_SARS2"]:
            rec[k] = r.get(k, "")
        out.append(rec)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), delimiter="\t")
        w.writeheader()
        w.writerows(out)
    print(f"[r5] rows={len(out)} dropped={dict(dropped)} -> {OUT}")
    print("[r5] backbones:", len(targets))
    for t in targets:
        n = sum(1 for r in out if r["group"] == t)
        print(f"   {t:28s} id={pct_id[t]:5.1f}%  rows={n:4d}  len={len(ung[t])}")


if __name__ == "__main__":
    main()
