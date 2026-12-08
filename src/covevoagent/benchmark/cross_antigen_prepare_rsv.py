#!/usr/bin/env python
"""G45 R4 — RSV F DMS (declared substitute for measles H, whose data are not deposited).

Measles H (Muñoz-Alía 2021, Cell Rep Med 2:100225) carries the data-availability
statement "The datasets supporting the current study are available from the
corresponding author on request" — no machine-readable deposit — so R4's INTENT (one
non-flu, non-CoV antigen carrying BOTH a monoclonal and a polyclonal arm, plus a
function phenotype) is executed on RSV F instead (dms-vep/RSV_Long_F_DMS): 7 mAbs
(IgG and Fab) + 5 human sera + cell entry, construct 504 aa, `sequential_site`
verified 9,818/9,818 against the construct sequence.
"""
import csv
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from covevoagent import paths

REPO = paths.repo_root()
RD = paths.data_dir() / "benchmark/rsv_dms"
OUT = REPO / "esm_fp" if False else paths.data_dir() / "prepared/g46_r4_rsv.tsv"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
MABS = ["Palivizumab", "Nirsevimab", "Clesrovimab", "Suptavumab", "RSM01", "1A2", "1B6"]


def readfa(p):
    return "".join(l.strip() for l in open(p) if not l.startswith(">"))


def main():
    construct = readfa(RD / "rsv_protein.fasta")
    labels, dropped = {}, Counter()
    sera_cols = None
    for f in RD.glob("all_hSera.csv"):
        for r in csv.DictReader(open(f)):
            sera_cols = [c for c in r if c.startswith("hSerum_")]
            key = (r["sequential_site"], r["wildtype"], r["mutant"])
            if r["wildtype"] not in AA20 or r["mutant"] not in AA20:
                dropped["non_canonical"] += 1
                continue
            if construct[int(r["sequential_site"]) - 1] != r["wildtype"]:
                dropped["wildtype_mismatch"] += 1
                continue
            d = labels.setdefault(key, {"sera": {}, "mab": {}, "entry": "", "region": r["region"]})
            for c in sera_cols:
                if r[c] not in ("", "NA"):
                    d["sera"][c] = float(r[c])
            if r["cell entry"] not in ("", "NA"):
                d["entry"] = float(r["cell entry"])
    for ab in MABS:
        for r in csv.DictReader(open(RD / f"{ab}.csv")):
            key = (r["sequential_site"], r["wildtype"], r["mutant"])
            if key not in labels:
                continue
            col = f"{ab}-IgG escape"
            if col in r and r[col] not in ("", "NA"):
                labels[key]["mab"][ab] = float(r[col])
    rows = []
    for (site, wt, mut), d in labels.items():
        rec = {"dataset": "r4_rsv", "group": "RSV_F", "backbone_id": "RSV_Long_F",
               "backbone_sequence": construct, "position": int(site),
               "wt_aa": wt, "mut_aa": mut, "rsv_site": site, "region": d["region"],
               "cell_entry": d["entry"]}
        for c in sera_cols:
            rec[c] = d["sera"].get(c, "")
        for ab in MABS:
            rec[ab] = d["mab"].get(ab, "")
        rows.append(rec)
    rows.sort(key=lambda r: r["position"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"[r4] rows={len(rows)} dropped={dict(dropped)} -> {OUT}")
    print(f"[r4] sera columns={sera_cols}")
    for ab in MABS:
        print(f"   {ab:14s} labelled={sum(1 for r in rows if r[ab] != '')}")
    print(f"   cell_entry labelled={sum(1 for r in rows if r['cell_entry'] != '')}")


if __name__ == "__main__":
    main()
