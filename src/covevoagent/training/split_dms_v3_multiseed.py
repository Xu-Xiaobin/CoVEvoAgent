#!/usr/bin/env python
"""A1 — Position multi-seed CV: re-partition dms_v3 by position 164/20/17 x K seeds.

Reads the existing dms_v3 prepared rows (train+valid+test union, all features
intact), groups by position, and writes K deterministic re-splits to
prepared/dms_v3_multiseed/seed_{k}/{train,valid,test}.tsv (same column schema).

Usage: python scripts/split_dms_v3_multiseed.py [--seeds 5] [--seed0 1]
"""
import argparse
import csv
import random
from pathlib import Path
from covevoagent import paths

PREP = Path((str(paths.data_dir() / "prepared") + '/dms_v3'))
OUT = Path((str(paths.data_dir() / "prepared") + '/dms_v3_multiseed'))
N_TRAIN, N_VALID, N_TEST = 164, 20, 17


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=1)
    args = ap.parse_args()

    rows = []
    fieldnames = None
    for split in ("train", "valid", "test"):
        with open(PREP / f"dms_v3_{split}.tsv") as fh:
            rdr = csv.DictReader(fh, delimiter="\t")
            if fieldnames is None:
                fieldnames = rdr.fieldnames
            rows.extend(list(rdr))
    print(f"union rows: {len(rows)}; columns: {len(fieldnames)}")

    positions = sorted({int(r["position"]) for r in rows})
    assert len(positions) == N_TRAIN + N_VALID + N_TEST, (
        f"expected {N_TRAIN + N_VALID + N_TEST} positions, got {len(positions)}")
    rows_by_pos = {p: [r for r in rows if int(r["position"]) == p] for p in positions}

    for k in range(args.seed0, args.seed0 + args.seeds):
        rng = random.Random(42 + k)
        shuffled = positions[:]
        rng.shuffle(shuffled)
        assignment = {}
        for p in shuffled[:N_TRAIN]:
            assignment[p] = "train"
        for p in shuffled[N_TRAIN:N_TRAIN + N_VALID]:
            assignment[p] = "valid"
        for p in shuffled[N_TRAIN + N_VALID:]:
            assignment[p] = "test"
        out_dir = OUT / f"seed_{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "valid", "test"):
            sel = [r for p in shuffled for r in rows_by_pos[p] if assignment[p] == split]
            with open(out_dir / f"dms_v3_{split}.tsv", "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
                wr.writeheader()
                wr.writerows(sel)
            print(f"seed {k}: {split}={len(sel)} rows "
                  f"({len({r['position'] for r in sel})} positions)")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
