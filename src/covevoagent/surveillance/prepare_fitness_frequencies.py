#!/usr/bin/env python
"""G11 — Step A: mutation frequencies from RBD sequence data (all time windows).

Streams the prepared aligned RBD tables (drop56) for train / time_val / test,
computes single amino-acid substitutions vs the Wuhan-Hu-1 RBD reference for
every sample, and aggregates weekly frequencies per mutation.

Outputs -> esm_rbd_dapt/output/fitness_forecast/
  mutation_weekly_frequency.tsv   (mutation, week, count, week_total, frequency)
  train_era_mutations.tsv         (mutation, position, wt_aa, mut_aa, n_train_samples, first_train_week, last_train_week)
"""
import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from covevoagent import paths

OUT_DIR = paths.output_dir() / "fitness_forecast"

RBD_FILES = {
    "train": paths.data_dir() / "prepared/full_seqid_aligned/rbd_train.drop56.tsv",
    "time_val": paths.data_dir() / "prepared/full_seqid_aligned/rbd_time_val.drop56.tsv",
    "test": paths.data_dir() / "prepared/full_seqid_aligned/rbd_test.drop56.tsv",
}
TRAIN_WINDOW_END = "2022-12-31"
TEST_WINDOW_START = "2024-01-01"
TEST_WINDOW_END = "2025-12-31"
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

LOGGER = logging.getLogger("prepare_fitness_frequencies")


def setup_logging():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        handlers=[logging.FileHandler(OUT_DIR / "prepare_fitness_frequencies.log"),
                  logging.StreamHandler(sys.stdout)],
    )


def load_reference() -> str:
    """Wuhan-Hu-1 RBD (first record of the train file)."""
    with open(RBD_FILES["train"]) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row["sequence_id"] == "EPI_ISL_402124":
                return row["sequence"].strip().upper()
        raise SystemExit("EPI_ISL_402124 not found in train RBD file")


def extract_mutations(seq: str, ref: str) -> list[str]:
    """Single AA substitutions vs reference; handles rare indels via alignment.

    Prefix/suffix common runs are matched positionally; the middle region is
    aligned with difflib. Equal-length replace blocks are decomposed
    positionally (adjacent substitutions); unequal-length blocks (indels) are
    skipped, as are non-standard residues.
    """
    import difflib

    L, R = len(seq), len(ref)
    out = []
    p = 0
    while p < min(L, R) and ref[p] == seq[p]:
        p += 1
    s = 0
    while s < min(L, R) - p and ref[R - 1 - s] == seq[L - 1 - s]:
        s += 1
    mr, ms = ref[p : R - s], seq[p : L - s]

    def emit(i_ref, a, b):
        if a in STANDARD_AA and b in STANDARD_AA:
            out.append(f"{a}{319 + i_ref}{b}")

    if len(mr) <= 2 and len(ms) <= 2:
        for i, (a, b) in enumerate(zip(mr, ms)):
            if a != b:
                emit(p + i, a, b)
        return out
    sm = difflib.SequenceMatcher(None, mr, ms, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):  # equal-length: positional decomposition
                a, b = mr[i1 + k], ms[j1 + k]
                if a != b:
                    emit(p + i1 + k, a, b)
        # delete/insert/unequal replace: indel region, skip
    return out


def stream_file(path: Path, ref: str, split: str):
    """Yield (week, mutation) pairs for all samples with valid dates."""
    import datetime as dt

    total = 0
    bad = 0
    for chunk in pd.read_csv(path, sep="\t", usecols=["sequence", "collection_date"],
                             chunksize=200_000, dtype=str):
        seqs = chunk["sequence"].fillna("")
        dates = chunk["collection_date"].fillna("")
        for seq, date in zip(seqs, dates):
            total += 1
            seq = seq.strip()
            if not seq or not seq.isascii() or not (180 <= len(seq) <= 230):
                bad += 1
                continue
            date = str(date)[:10]
            if not date or len(date) != 10:
                continue
            try:
                d = dt.date.fromisoformat(date)
            except ValueError:
                continue
            week = (d - dt.timedelta(days=d.weekday())).isoformat()
            for mut in extract_mutations(seq.upper(), ref):
                yield week, mut
    LOGGER.info("%s: %d rows, %d skipped (bad seq)", split, total, bad)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_train_samples", type=int, default=5,
                        help="min train-era samples for a mutation to enter the scored set")
    args = parser.parse_args()
    setup_logging()
    ref = load_reference()
    LOGGER.info("reference RBD (Wuhan-Hu-1): len=%d", len(ref))

    counts: dict[tuple[str, str], int] = {}   # (week, mutation) -> n
    week_totals: dict[str, int] = {}          # week -> n samples with valid date
    for split, path in RBD_FILES.items():
        t0 = 0
        n_mut_rows = 0
        for week, mut in stream_file(path, ref, split):
            key = (week, mut)
            counts[key] = counts.get(key, 0) + 1
            week_totals[week] = week_totals.get(week, 0) + 1
            n_mut_rows += 1
        LOGGER.info("%s done, %d mutation events", split, n_mut_rows)

    with open(OUT_DIR / "mutation_weekly_frequency.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["mutation", "week", "count", "week_total", "frequency"])
        for (week, mut), n in sorted(counts.items()):
            tot = week_totals[week]
            w.writerow([mut, week, n, tot, f"{n / tot:.8f}"])
    LOGGER.info("weekly frequency table: %d rows, %d weeks", len(counts), len(week_totals))

    # train-era mutation set
    train_muts: dict[str, dict] = {}
    for (week, mut), n in counts.items():
        if week <= TRAIN_WINDOW_END:
            d = train_muts.setdefault(mut, {"n": 0, "first": week, "last": week})
            d["n"] += n
            d["first"] = min(d["first"], week)
            d["last"] = max(d["last"], week)
    with open(OUT_DIR / "train_era_mutations.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["mutation", "position", "wt_aa", "mut_aa", "n_train_samples",
                    "first_train_week", "last_train_week"])
        kept = 0
        for mut, d in sorted(train_muts.items()):
            if d["n"] < args.min_train_samples:
                continue
            pos = int(mut[1:-1])
            if not (331 <= pos <= 531):
                continue  # outside DMS/v3 position space
            w.writerow([mut, pos, mut[0], mut[-1], d["n"], d["first"], d["last"]])
            kept += 1
        LOGGER.info("train-era mutations (pos 331-531, >=%d samples): %d",
                    args.min_train_samples, kept)


if __name__ == "__main__":
    main()
