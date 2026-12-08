#!/usr/bin/env python
"""R2a: sequence-content-level cross-window duplicate statistics (reviewer point 2).
Exact duplicates + earliest-window reassignment + sampled k-mer near-duplicate estimate."""
import argparse, csv, random
from collections import Counter
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def stream_seqs(path, seq_col="sequence"):
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            yield row.get(seq_col, "").strip().upper()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_train.tsv"))
    ap.add_argument("--val", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_time_val.tsv"))
    ap.add_argument("--test", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_test.tsv"))
    ap.add_argument("--near_dup_sample", type=int, default=10000)
    ap.add_argument("--index_sample", type=int, default=250000)
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r2a_sequence_dedup_stats.json"))
    args = ap.parse_args()
    rep = {"windows": {}, "cross_window_exact_overlap": {}, "earliest_window_reassignment": {},
           "near_duplicate_estimate": {}}

    sets = {}
    for name, path in [("train", args.train), ("time_val", args.val), ("test", args.test)]:
        n = 0; uniq = set()
        for s in stream_seqs(path):
            n += 1; uniq.add(s)
        sets[name] = uniq
        rep["windows"][name] = {"rows": n, "unique_sequences": len(uniq),
                                "duplicate_fraction": round(1 - len(uniq) / max(1, n), 4)}
    for a, b in [("train", "time_val"), ("train", "test"), ("time_val", "test")]:
        inter = sets[a] & sets[b]
        rep["cross_window_exact_overlap"][f"{a}_and_{b}"] = {
            "n_shared_unique_sequences": len(inter),
            "share_of_later_window": round(len(inter) / max(1, len(sets[b])), 4)}
    # earliest-window reassignment
    earliest = {}
    for name in ["train", "time_val", "test"]:
        for s in sets[name]:
            earliest.setdefault(s, name)
    moved = Counter()
    for name in ["time_val", "test"]:
        for s in sets[name]:
            moved[(earliest[s], name)] += 1
    rep["earliest_window_reassignment"] = {f"{k[0]}->{k[1]}": v for k, v in sorted(moved.items())}
    # sampled k-mer near-duplicate estimate: test vs train index
    rng = random.Random(42)
    train_sample = rng.sample(list(sets["train"]), min(args.index_sample, len(sets["train"])))
    K = 12
    kmers = {}
    for si, s in enumerate(train_sample):
        for i in range(0, len(s) - K + 1, K):
            kmers.setdefault(s[i:i + K], set()).add(si)
    test_sample = rng.sample(list(sets["test"]), min(args.near_dup_sample, len(sets["test"])))
    near = 0
    for s in test_sample:
        cand = Counter()
        for i in range(0, len(s) - K + 1, K):
            for si in kmers.get(s[i:i + K], ()):
                cand[si] += 1
        if any(c >= 8 for c in cand.values()):
            near += 1
    rep["near_duplicate_estimate"] = {
        "method": f"test sequence shares >=8 of ~18 non-overlapping {K}-mers with a sampled train sequence",
        "test_sampled": len(test_sample), "train_indexed": len(train_sample),
        "n_near_duplicates": near,
        "near_duplicate_fraction": round(near / max(1, len(test_sample)), 4),
        "note": "lower bound on near-duplicates (index built on a sample only)"}
    import json
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))

if __name__ == "__main__":
    main()
