#!/usr/bin/env python
"""R9a prep (ACP): rebuild time windows and DMS splits for an arbitrary training cutoff.
1. Time windows: train = RBD rows with collection_date < cutoff; time_val = cutoff..cutoff+1y;
   test = later (3/6/12-month slices reported by eval afterwards).
2. DMS: keep DMS rows whose experiment date <= cutoff is enforced upstream by the caller's
   data availability (Wuhan-era DMS for 2021 cutoffs; BA.1/BA.2 added for 2022-06+);
   recompute foldwise site priors via prepare_dms_v3_features_foldwise.py logic.
NOTE: DMS experiment-date filtering uses the source_study/assay availability map in
For the 2021-06 cutoff, Wuhan binding and expression only. Adjust --dms_sources accordingly."""
import argparse, csv, shutil
from datetime import date
from pathlib import Path
import subprocess, sys
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--train_table", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_train.tsv"))
    ap.add_argument("--val_table", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_time_val.tsv"))
    ap.add_argument("--test_table", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_test.tsv"))
    args = ap.parse_args()
    cutoff = date.fromisoformat(args.cutoff)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    # merge the three window tables and re-bucket by the new cutoff
    rows = []
    header = None
    for path in (args.train_table, args.val_table, args.test_table):
        with open(path, encoding="utf-8") as f:
            h = f.readline().rstrip("\n").split("\t")
            if header is None:
                header = h
            elif h != header:
                raise ValueError(f"header mismatch in {path}")
            rows.extend(dict(zip(header, line.rstrip("\n").split("\t"))) for line in f)
    def date_of(r):
        try:
            return date.fromisoformat(str(r["collection_date"])[:10])
        except ValueError:
            return None
    buckets = {"rbd_train.tsv": [], "rbd_time_val.tsv": [], "rbd_test.tsv": []}
    for r in rows:
        d = date_of(r)
        if d is None:
            continue
        if d < cutoff:
            buckets["rbd_train.tsv"].append(r)
        elif d < date(cutoff.year + 1, cutoff.month, cutoff.day):
            buckets["rbd_time_val.tsv"].append(r)
        else:
            buckets["rbd_test.tsv"].append(r)
    for name, rs in buckets.items():
        with open(out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, delimiter="\t", fieldnames=header)
            w.writeheader(); w.writerows(rs)
        print(f"{name}: {len(rs)} rows")
    print("NOTE: DMS split for this cutoff must be prepared with the project's DMS tables;")
    print("      then run prepare_dms_v3_features_foldwise.py for foldwise priors.")

if __name__ == "__main__":
    main()
