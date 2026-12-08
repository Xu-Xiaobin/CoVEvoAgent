#!/usr/bin/env python
"""R2d prep (local): lineages present in test-era windows but absent from the train window."""
import argparse, csv
from pathlib import Path
from covevoagent import paths
PROJECT = paths.repo_root() / "src/covevoagent"
def lineages(p):
    out = set()
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ln = str(r.get("lineage", "")).strip()
            if ln:
                out.add(ln.split(".")[0] if not ln.startswith(("BA.", "XBB", "BQ.")) else ln.split(".")[0] + "." + ln.split(".")[1] if "." in ln else ln)
    return out
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_train.tsv"))
    ap.add_argument("--test", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_test.tsv"))
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r2d_lineage_holdout.txt"))
    args = ap.parse_args()
    train, test = lineages(args.train), lineages(args.test)
    holdout = sorted(test - train)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(holdout) + "\n")
    print(f"train-era lineages: {len(train)}; test-only roots: {len(holdout)}")
    print(holdout[:40])
if __name__ == "__main__":
    main()
