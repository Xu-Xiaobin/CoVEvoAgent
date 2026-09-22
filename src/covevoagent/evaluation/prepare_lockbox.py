#!/usr/bin/env python
"""R3a stage 2 prep (local): draw the lockbox position fold ONCE, excluding every
position that ever appeared in a prior eval test set (development evidence). Modes:
  single -> LY-CoV1404 dms_v3 data (3 backgrounds; the paper's main escape claim)
  panel  -> Tier-2 22-condition panel (19 mAb + 3 cocktails, Wuhan background)
The lockbox fold must not be inspected before the frozen method is evaluated."""
import argparse, csv, glob, json, random
from collections import Counter
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def read_tsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def prior_test_positions():
    pos = set()
    for p in glob.glob(str(PROJECT / "output/dms_sft/**/dms_sft_v3_predictions_test.tsv"), recursive=True):
        try:
            for r in read_tsv(p):
                pos.add(int(r["position"]))
        except (ValueError, KeyError):
            continue
    return pos

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="single", choices=["single", "panel"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_test_positions", type=int, default=20)
    ap.add_argument("--n_valid_positions", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20240913)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    if args.mode == "single":
        files = [PROJECT / "prepared/dms_v3/dms_v3_train.tsv",
                 PROJECT / "prepared/dms_v3/dms_v3_valid.tsv",
                 PROJECT / "prepared/dms_v3/dms_v3_test.tsv"]
    else:
        files = [PROJECT / "prepared/tier2_panel/tier2_train.tsv",
                 PROJECT / "prepared/tier2_panel/tier2_valid.tsv",
                 PROJECT / "prepared/tier2_panel/tier2_test.tsv"]
    rows = [r for f in files for r in read_tsv(f)]
    positions = sorted({int(r["position"]) for r in rows})
    prior = prior_test_positions()
    eligible = [p for p in positions if p not in prior]
    rng.shuffle(eligible)
    test_pos = set(eligible[:args.n_test_positions])
    valid_pos = set(eligible[args.n_test_positions:args.n_test_positions + args.n_valid_positions])
    # training may include positions seen in prior test splits (only lockbox test/valid must be untouched)
    train_pos = set(positions) - test_pos - valid_pos
    buckets = {"train": [], "valid": [], "test": []}
    for r in rows:
        p = int(r["position"])
        buckets["train" if p in train_pos else "valid" if p in valid_pos else "test"].append(r)
    names = list(rows[0])
    for name, rs in buckets.items():
        rs = sorted(rs, key=lambda x: (x.get("assay_name", ""), x["variant_id"]))
        with open(out / f"lockbox_{name}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, delimiter="\t", fieldnames=names, extrasaction="ignore")
            w.writeheader(); w.writerows(rs)
    manifest = {
        "mode": args.mode, "seed": args.seed,
        "n_positions_total": len(positions),
        "n_positions_excluded_as_prior_test": len(set(positions) & prior),
        "lockbox_test_positions": sorted(test_pos),
        "lockbox_valid_positions": sorted(valid_pos),
        "rows": {k: len(v) for k, v in buckets.items()},
        "targets": sorted({r["target"] for r in rows}),
        "conditions": dict(Counter(r.get("assay_name") for r in rows)),
        "note": "Do NOT inspect lockbox test metrics until the frozen method runs once. "
                "Foldwise priors must be recomputed on lockbox_train only (foldwise script).",
    }
    with open(out / "lockbox_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest, indent=1))

if __name__ == "__main__":
    main()
