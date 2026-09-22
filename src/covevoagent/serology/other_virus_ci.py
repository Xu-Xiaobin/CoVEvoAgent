#!/usr/bin/env python
"""R10a: cross-pathogen per-target confidence intervals, sign tests, multiple-testing
correction (reviewer point 10). Input: output/other_virus/zero_shot_eval.json."""
import argparse, json
import numpy as np
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_file", default=str(PROJECT/"output/other_virus/zero_shot_eval.json"))
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r10a_other_virus_ci.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(7)
    data = json.load(open(args.in_file))
    rep = {}
    all_p = []
    for virus, sub in data.items():
        per = sub.get("per_target", {})
        vals = np.asarray([float(v) for v in per.values()])
        if len(vals) == 0:
            continue
        n_boot = 2000
        boots = [float(np.mean(rng.choice(vals, len(vals), replace=True))) for _ in range(n_boot)]
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        npos = int((vals > 0).sum())
        # binomial sign test (two-sided)
        from math import comb
        n = len(vals)
        p_sign = 2 * sum(comb(n, k) for k in range(min(npos, n - npos) + 1)) / (2 ** n)
        tstat = float(vals.mean() / (vals.std(ddof=1) / np.sqrt(n))) if n > 1 else float("nan")
        rep[virus] = {
            "n_targets": int(n), "mean": round(float(vals.mean()), 4),
            "median": round(float(np.median(vals)), 4),
            "bootstrap_ci95": [round(ci[0], 4), round(ci[1], 4)],
            "n_positive_targets": npos, "sign_test_p": round(p_sign, 4),
            "t_stat": round(tstat, 4),
            "per_target_range": [round(float(vals.min()), 4), round(float(vals.max()), 4)],
        }
        for name, v in per.items():
            all_p.append((virus, name, float(v)))
    # Benjamini-Hochberg across virus-level sign tests (target entries inside one virus are
    # not independent; correction is applied at the virus level).
    virus_names = list(rep.keys())
    pvals = np.asarray([rep[v]["sign_test_p"] for v in virus_names], dtype=float)
    order = np.argsort(pvals)
    ranked = np.empty(len(pvals)); ranked[order] = np.arange(1, len(pvals) + 1)
    bh = np.minimum(1, pvals * len(pvals) / ranked)
    rep["bh_correction"] = {
        "n_viruses": len(pvals),
        "bh_p_per_virus": {v: round(float(bh[i]), 4) for i, v in enumerate(virus_names)},
        "note": "BH applied at virus level; per-target entries inside a virus share assay/selection context."}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "bh_correction"}, indent=1))
    print(rep.get("bh_correction"))
    print("written:", args.out)

if __name__ == "__main__":
    main()
