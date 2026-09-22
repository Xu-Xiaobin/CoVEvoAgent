#!/usr/bin/env python
"""R2b prep (local): emit unique-haplotype eval tables for the time windows.
Each unique RBD sequence is assigned to its EARLIEST window; duplicates in later
windows are excluded from those windows' eval sets."""
import argparse, csv
from collections import defaultdict
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_train.tsv"))
    ap.add_argument("--val", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_time_val.tsv"))
    ap.add_argument("--test", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_test.tsv"))
    ap.add_argument("--out_dir", default=str(PROJECT/"output/reviewer_response/r2b_unique_haplotypes"))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    def read_rows(p):
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    earliest = {}
    for name, path in [("train", args.train), ("time_val", args.val), ("test", args.test)]:
        rows = read_rows(path)
        kept = []
        for r in rows:
            seq = r["sequence"].strip().upper()
            owner = earliest.setdefault(seq, name)
            if owner == name:
                kept.append(r)
        with open(out / f"rbd_{name}_unique.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, delimiter="\t", fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(kept)
        print(f"{name}: {len(rows)} rows -> {len(kept)} unique-first-window rows")
    print("written:", out)

if __name__ == "__main__":
    main()
