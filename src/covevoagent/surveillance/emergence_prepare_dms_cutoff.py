#!/usr/bin/env python
"""R9a prep (local): DMS cutoff filtering + fresh position-holdout re-split per rolling origin.
Availability map (publication dates):
- Starr et al. 2020 (Cell): Wuhan-Hu-1 ACE2 binding + RBD expression -> all cutoffs.
- Starr et al. 2022 (medRxiv/Science, published 2022-02/03): BA.1/BA.2 binding/expression -> 2022-06+ only.
- Starr et al. PLOS Pathogens 2022 (pubmed 36399443, released 2022-08): LY-CoV1404 escape -> excluded for
  every cutoff <= 2022-06 (strict). The earlier attribution to Cao et al. was wrong: it is the label table's own
  provenance field (`source_study` / `pubmed_id` in dms_v2_standardized_raw.tsv) that identifies Starr.
For 2021-06-30 / 2021-12-31 -> Wuhan binding+expression only (matches the zero-leakage R8 line)."""
import argparse, csv, hashlib, json, random
from collections import Counter
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
STD = PROJECT / "prepared/dms_v2/dms_v2_standardized_raw.tsv"

AVAIL = {
    "2021-06-30": {"targets": {"Wuhan_Hu_1"}, "assays": {"ACE2_binding", "RBD_expression"}},
    "2021-12-31": {"targets": {"Wuhan_Hu_1"}, "assays": {"ACE2_binding", "RBD_expression"}},
    "2022-06-30": {"targets": {"Wuhan_Hu_1", "Omicron_BA1", "Omicron_BA2"},
                   "assays": {"ACE2_binding", "RBD_expression"}},
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True, choices=sorted(AVAIL))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--test_fraction", type=float, default=0.10)
    ap.add_argument("--valid_fraction", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    spec = AVAIL[args.cutoff]
    seed = args.seed if args.seed is not None else int(hashlib.md5(args.cutoff.encode()).hexdigest(), 16) % (2**31)
    rng = random.Random(seed)

    with open(STD, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if r["target"] in spec["targets"] and r["assay_name"] in spec["assays"]]
    positions = sorted({int(r["position"]) for r in rows})
    n_test = max(15, int(len(positions) * args.test_fraction))
    n_valid = max(15, int(len(positions) * args.valid_fraction))
    rng.shuffle(positions)
    test_pos = set(positions[:n_test]); valid_pos = set(positions[n_test:n_test + n_valid])
    train_pos = set(positions[n_test + n_valid:])
    buckets = {"train": [], "valid": [], "test": []}
    for r in rows:
        p = int(r["position"])
        buckets["train" if p in train_pos else "valid" if p in valid_pos else "test"].append(r)
    for name, rs in buckets.items():
        rs = sorted(rs, key=lambda x: (x["variant_id"], x["assay_name"]))
        with open(out / f"dms_v3_{name}.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, delimiter="\t", fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rs)
    manifest = {
        "cutoff": args.cutoff, "seed": seed,
        "dms_availability": {"targets": sorted(spec["targets"]), "assays": sorted(spec["assays"]),
                             "note": "LY-CoV1404 escape excluded (source study Starr et al. PLOS Pathogens 2022, pubmed 36399443, released 2022-08 > cutoff); BA.1/BA.2 added for 2022-06 (Starr 2022-02/03)"},
        "n_positions": len(positions), "n_test_positions": len(test_pos),
        "n_valid_positions": len(valid_pos), "n_train_positions": len(train_pos),
        "rows": {k: len(v) for k, v in buckets.items()},
        "assay_rows": dict(Counter(r["assay_name"] for r in rows)),
        "target_rows": dict(Counter(r["target"] for r in rows)),
    }
    with open(out / "dms_cutoff_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest, indent=1))

if __name__ == "__main__":
    main()
