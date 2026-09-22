#!/usr/bin/env python
"""Merge per-origin R9a emergence-replay JSONs into one table (local, CPU)."""
import argparse, json
from pathlib import Path
from covevoagent import paths

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=(str(paths.output_dir()) + '/reviewer_response/r9a_replay_*/emergence_replay.json'))
    ap.add_argument("--out", default=(str(paths.output_dir()) + '/reviewer_response/r9a_replay_summary.json'))
    args = ap.parse_args()
    import glob
    rows = []
    for p in sorted(glob.glob(args.glob)):
        d = json.load(open(p))
        row = {"cutoff": d["cutoff"], "n_rare": d["n_rare_cohort"],
               "escape_in_head": d["escape_in_head"], "windows": d["windows"]}
        for k, v in d.get("score_vs_outcome", {}).get("gain", {}).items():
            row[f"{k}_rho"] = v["spearman"]
        for k, v in d.get("baseline_vs_gain", {}).items():
            row[f"baseline_{k}"] = v
        for k, v in d.get("partial_vs_gain", {}).items():
            if k.endswith("ctrl_growth_8wk"):
                row[f"partial_{k.split('|')[0]}"] = v["spearman"]
        rows.append(row)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    cols = ["cutoff", "n_rare", "escape_in_head", "pred_fitness_plus_escape_rho", "pred_fitness_rho",
            "dapt_pllr_rho", "baseline_growth_8wk", "baseline_age_weeks",
            "partial_pred_fitness_plus_escape"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))
    print("written:", out)

if __name__ == "__main__":
    main()
