#!/usr/bin/env python
"""R1b: Recompute label-derived site priors fold-internally (train split only) and emit
feature variants: global(fold-internal), uniform, hierarchical, noprior.
Reviewer point 1: priors must use training labels only; unseen positions get
uniform / hierarchical fallback; a no-prior variant supports the ablation retrain."""
import argparse, csv, math
from collections import defaultdict
from pathlib import Path

PRIOR_COLS = ("is_key_escape_site", "site_total_escape", "site_max_escape")

def read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def write(rows, names, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, names, delimiter="\t", extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def is_escape(r):
    return str(r.get("assay_name", "")).lower().replace("_", "").startswith("lycov1404") or \
           "escape" in str(r.get("assay_name", "")).lower()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--valid_file", default=None)
    ap.add_argument("--test_file", default=None)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--variant", default="all", choices=["all", "global", "uniform", "hier", "noprior"])
    args = ap.parse_args()

    train = read(args.train_file)
    esc = [r for r in train if is_escape(r)]
    # fold-internal site aggregates from TRAIN rows only
    pos_total = defaultdict(list); pos_max = defaultdict(float)
    for r in esc:
        try:
            pos_total[r["position"]].append(float(r.get("site_total_escape") or 0))
        except (TypeError, ValueError):
            pos_total[r["position"]].append(0.0)
        try:
            pos_max[r["position"]] = max(pos_max[r["position"]], float(r.get("site_max_escape") or 0) or 0)
        except (TypeError, ValueError):
            pass
    train_total = {p: sum(v) / len(v) for p, v in pos_total.items()}
    train_max = dict(pos_max)
    train_key = {p: int(any(float(r.get("is_key_escape_site") or 0) > 0 for r in esc if r["position"] == p))
                 for p in pos_total}
    # tier means (hierarchical prior): RBM vs non-RBM by position
    def tier(p):
        return "rbm" if 438 <= int(p) <= 506 else "other"
    tier_mean = defaultdict(lambda: [0.0, 0])
    for p, v in train_total.items():
        tier_mean[tier(p)][0] += v; tier_mean[tier(p)][1] += 1
    tier_avg = {t: s / n for t, (s, n) in tier_mean.items() if n}
    uniform_total = sum(train_total.values()) / len(train_total) if train_total else 0.0
    uniform_max = sum(train_max.values()) / len(train_max) if train_max else 0.0

    def apply(rows, mode):
        out = []
        for r in rows:
            p = r.get("position", "")
            r = dict(r)
            if mode == "noprior":
                for c in PRIOR_COLS:
                    r[c] = 0
            else:
                if is_escape(r) and p in train_total:
                    tot, mx, key = train_total[p], train_max[p], train_key[p]
                elif is_escape(r) and mode == "uniform":
                    tot, mx, key = uniform_total, uniform_max, 0
                elif is_escape(r) and mode == "hier":
                    t = tier_avg.get(tier(p), uniform_total)
                    tot, mx, key = t, uniform_max, 0
                else:
                    tot, mx, key = 0.0, 0.0, 0
                r["site_total_escape"], r["site_max_escape"], r["is_key_escape_site"] = tot, mx, key
            out.append(r)
        return out

    names = list(train[0])
    variants = {"global": apply, "uniform": apply, "hier": apply, "noprior": apply}
    for mode in (["global", "uniform", "hier", "noprior"] if args.variant == "all" else [args.variant]):
        for tag, rows in [("train", train)] + \
                         ([("valid", read(args.valid_file))] if args.valid_file else []) + \
                         ([("test", read(args.test_file))] if args.test_file else []):
            write(variants[mode](rows, mode), names, f"{args.output_dir}/dms_v3_{tag}_{mode}.tsv")
    # report
    rep = {
        "n_train_rows": len(train), "n_train_escape_rows": len(esc),
        "n_train_positions_with_prior": len(train_total),
        "uniform_total_prior": round(uniform_total, 6), "uniform_max_prior": round(uniform_max, 6),
        "tier_means": {k: round(v, 6) for k, v in tier_avg.items()},
        "variants_written": list(variants),
    }
    import json
    with open(f"{args.output_dir}/foldwise_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))

if __name__ == "__main__":
    main()
