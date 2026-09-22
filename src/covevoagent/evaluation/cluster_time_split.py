#!/usr/bin/env python
"""R2c prep/analysis (ACP): identity-cluster the time windows and reassign clusters to
their earliest window. Uses mmseqs when available; otherwise exact-hash clustering
(100% identity) with a clear note that 95/98% require mmseqs."""
import argparse, csv, shutil, subprocess
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity", type=float, default=1.0, choices=[1.0, 0.98, 0.95])
    ap.add_argument("--train", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_train.tsv"))
    ap.add_argument("--val", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_time_val.tsv"))
    ap.add_argument("--test", default=str(PROJECT/"prepared/full_seqid_aligned/rbd_test.tsv"))
    ap.add_argument("--out_dir", default=str(PROJECT/"output/reviewer_response/r2c_cluster_split"))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    def read_rows(p):
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    mmseqs = shutil.which("mmseqs")
    report = {"identity": args.identity, "tool": "mmseqs" if mmseqs else "exact_hash_fallback",
              "note": ""}
    cluster_of = {}
    if mmseqs and args.identity < 1.0:
        # mmseqs fails on the /mnt/aoss shared mount (createdb exits with code 13 on ACP nodes)
        # -- keep every scratch file in the node-local $TMPDIR (createdb was verified to work
        # on local disk there) and copy the results back to the output directory.
        import os
        scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"r2c_mmseqs_{args.identity}"
        scratch.mkdir(parents=True, exist_ok=True)
        fa = scratch / "all.fasta"
        with open(fa, "w", encoding="utf-8") as f:
            for name, path in [("train", args.train), ("val", args.val), ("test", args.test)]:
                with open(path, encoding="utf-8") as g:
                    for r in csv.DictReader(g, delimiter="\t"):
                        f.write(f">{name}|{r.get('sequence_id','')}\n{r['sequence']}\n")
        subprocess.run([mmseqs, "easy-cluster", str(fa), str(scratch / "clu"),
                        str(scratch / "mmseqs_tmp"), "--min-seq-id", str(args.identity),
                        "-c", "0.8", "--cov-mode", "1"], check=True)
        rep = {}
        for line in open(scratch / "clu_cluster.tsv", encoding="utf-8"):
            parts = line.strip().split("\t")
            rep[parts[0]] = parts[1]
        for name, path in [("train", args.train), ("val", args.val), ("test", args.test)]:
            with open(path, encoding="utf-8") as g:
                for r in csv.DictReader(g, delimiter="\t"):
                    cluster_of[(name, r["sequence_id"])] = rep.get(r["sequence_id"], r["sequence_id"])
        import shutil as _sh
        _sh.rmtree(scratch, ignore_errors=True)
    else:
        if args.identity < 1.0:
            report["note"] = "mmseqs not found; 95/98% clustering needs `conda install -c bioconda mmseqs2`. Ran exact (100%) fallback."
        # exact hash clustering
        seq_to_cluster = {}
        for name, path in [("train", args.train), ("val", args.val), ("test", args.test)]:
            with open(path, encoding="utf-8") as g:
                for r in csv.DictReader(g, delimiter="\t"):
                    cluster_of[(name, r["sequence_id"])] = seq_to_cluster.setdefault(
                        r["sequence"].strip().upper(), r["sequence"].strip().upper())
    # earliest window per cluster
    cluster_window = {}
    for (name, sid), c in cluster_of.items():
        w = cluster_window.setdefault(c, name)
        if name == "train":
            cluster_window[c] = "train"
        elif name == "val" and w == "test":
            cluster_window[c] = "val"
    from collections import Counter
    moves = Counter()
    for (name, sid), c in cluster_of.items():
        moves[(cluster_window[c], name)] += 1
    report["earliest_window_reassignment"] = {f"{a}->{b}": n for (a, b), n in sorted(moves.items())}
    import json
    with open(out / "cluster_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))

if __name__ == "__main__":
    main()
