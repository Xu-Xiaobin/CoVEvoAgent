#!/usr/bin/env python
"""G45 R2 — prepare all ProteinGym substitution assays for site-PLLR scoring.

ProteinGym rows carry only `mutated_sequence`; the backbone is that sequence with the
mutated position set back to the wild-type residue. Single-substitution rows only
(multi-mutant rows are counted and excluded, and the exclusion is reported).
Rows are emitted sorted by (assay, position) so that each forward batch holds
similar-length sequences.
"""
import csv
from collections import Counter
from pathlib import Path
from covevoagent import paths

PG = Path((str(paths.data_dir() / "benchmark") + '/proteingym/DMS_ProteinGym_substitutions'))
OUT = Path((str(paths.data_dir() / "prepared") + '/g46_r2_proteingym.tsv'))
AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def main():
    rows, dropped = [], Counter()
    for f in sorted(PG.glob("*.csv")):
        assay = f.stem
        for r in csv.DictReader(open(f)):
            m = r["mutant"]
            if len(m) < 3 or not m[1:-1].isdigit():
                dropped["multi_mutant_or_bad_label"] += 1
                continue
            pos, wt, mut = int(m[1:-1]), m[0], m[-1]
            seq = r["mutated_sequence"]
            if mut not in AA20 or wt not in AA20:
                dropped["non_canonical"] += 1
                continue
            if not (1 <= pos <= len(seq)) or seq[pos - 1] != mut:
                dropped["label_sequence_mismatch"] += 1
                continue
            backbone = seq[: pos - 1] + wt + seq[pos:]
            rows.append({"dataset": "r2_proteingym", "group": assay, "backbone_id": assay,
                         "backbone_sequence": backbone, "position": pos,
                         "wt_aa": wt, "mut_aa": mut,
                         "dms_score": r["DMS_score"], "dms_bin": r["DMS_score_bin"]})
    rows.sort(key=lambda r: (r["backbone_id"], r["position"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"[r2] assays={len({r['backbone_id'] for r in rows})} rows={len(rows)} "
          f"positions={len({(r['backbone_id'], r['position']) for r in rows})} "
          f"dropped={dict(dropped)} -> {OUT}")


if __name__ == "__main__":
    main()
