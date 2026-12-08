#!/usr/bin/env python
"""G45 R1 — prepare the H5N1 HA DMS for site-PLLR scoring.

Source: benchmark/other_virus/processed_H5_full.csv, verified 2026-09-19 to be a
value-identical, column-reordered copy of the upstream
dms-vep/Flu_H5_American-Wigeon_South-Carolina_2021-H5N1_DMS
results/summaries/phenotypes.csv (9,916/9,916 rows; all three phenotypes equal).
Position = upstream `sequential_site`, verified as the 1-based index into the
567-aa wt_sequence for all 9,916 rows (0 mismatches).
"""
import csv
from pathlib import Path
from covevoagent import paths

SRC = paths.data_dir() / "benchmark/other_virus/processed_H5_full.csv"
UP = paths.data_dir() / "benchmark/other_virus/h5_upstream_phenotypes.csv"
OUT = paths.data_dir() / "prepared/g46_r1_h5n1.tsv"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def main():
    up = {(r["wildtype"], r["site"], r["mutant"]): r
          for r in csv.DictReader(open(UP))}
    raw = list(csv.reader(open(SRC)))
    rows, dropped = [], 0
    for r in raw[1:]:
        phen = {r[7 + 2 * i]: r[8 + 2 * i] for i in range(3)}
        wt_aa, site, mut_aa = r[5], r[4], r[6]
        seq = r[1]
        u = up[(wt_aa, site, mut_aa)]
        ss = int(u["sequential_site"])
        if mut_aa not in AA20 or seq[ss - 1] != wt_aa or ss < 1 or ss > len(seq):
            dropped += 1
            continue
        rows.append({"dataset": "r1_h5n1", "group": "H5N1_HA",
                     "backbone_id": "H5N1_A_AmericanWigeon_SC21",
                     "backbone_sequence": seq,
                     "position": ss, "wt_aa": wt_aa, "mut_aa": mut_aa,
                     "h5_site": site, "region": u["region"],
                     "sera_escape": phen["species sera escape"],
                     "entry_293T": phen["entry in 293T cells"],
                     "stability": phen["stability"]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader(); w.writerows(rows)
    print(f"[r1] rows={len(rows)} dropped={dropped} -> {OUT}")
    print(f"[r1] labelled: sera={sum(1 for r in rows if r['sera_escape'])} "
          f"entry={sum(1 for r in rows if r['entry_293T'])} "
          f"stability={sum(1 for r in rows if r['stability'])}")


if __name__ == "__main__":
    main()
