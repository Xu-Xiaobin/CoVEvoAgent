#!/usr/bin/env python
"""R9b: split-conformal prediction intervals + reliability/ECE + per-target calibration drift,
using the formal v3 valid split as calibration and the test split as evaluation (reviewer point 9)."""
import argparse, csv, json
import numpy as np
from collections import defaultdict
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def read_tsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal_file", default=str(PROJECT/"output/dms_sft/dms_sft_v3_stageA2/eval_v3_independent/dms_sft_v3_predictions_valid.tsv"))
    ap.add_argument("--test_file", default=str(PROJECT/"output/dms_sft/dms_sft_v3_stageA2/eval_v3_independent/dms_sft_v3_predictions_test.tsv"))
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r9b_conformal_calibration.json"))
    args = ap.parse_args()

    def load(p):
        rows = read_tsv(p)
        g = defaultdict(list)
        for r in rows:
            g[(r["assay_name"], r["target"])].append((float(r["score_true"]), float(r["score_pred"])))
        return g

    cal, test = load(args.cal_file), load(args.test_file)
    rep = {"alpha": args.alpha, "conformal": {}, "reliability": {}}
    for key in sorted(set(cal) & set(test)):
        a, t = key
        yc = np.asarray([v[0] for v in cal[key]]); pc = np.asarray([v[1] for v in cal[key]])
        yt = np.asarray([v[0] for v in test[key]]); pt = np.asarray([v[1] for v in test[key]])
        if len(yc) < 20 or len(yt) < 20:
            continue
        res = np.abs(yc - pc)
        q = np.quantile(res, 1 - args.alpha)
        cov = float(np.mean(np.abs(yt - pt) <= q))
        width = float(2 * q)
        rep["conformal"][f"{a}|{t}"] = {
            "n_cal": int(len(yc)), "n_test": int(len(yt)),
            "q": round(q, 4), "interval_width": round(width, 4),
            "empirical_coverage": round(cov, 4),
            "target_coverage": round(1 - args.alpha, 4)}
        # reliability: 10 bins of predicted score
        order = np.argsort(pt)
        pt_s, yt_s = pt[order], yt[order]
        bins = np.array_split(np.arange(len(pt_s)), 10)
        ece, rows_ = 0.0, []
        for b in bins:
            if len(b) == 0:
                continue
            pbar, ybar = float(pt_s[b].mean()), float(yt_s[b].mean())
            ece += (len(b) / len(pt_s)) * abs(pbar - ybar)
            rows_.append({"bin_mean_pred": round(pbar, 4), "bin_mean_true": round(ybar, 4), "n": int(len(b))})
        rep["reliability"][f"{a}|{t}"] = {"ece": round(ece, 4), "bins": rows_}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep["conformal"], indent=1))
    print(json.dumps({k: {"ece": v["ece"]} for k, v in rep["reliability"].items()}, indent=1))
    print("written:", args.out)

if __name__ == "__main__":
    main()
