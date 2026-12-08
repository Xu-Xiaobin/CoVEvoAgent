#!/usr/bin/env python
"""R9a emergence replay (local, CPU): at a given training cutoff, rebuild the rare-mutation
cohort from weekly frequencies, join the cutoff-specific model scores, and quantify
prediction vs subsequent frequency gain — including epidemiological baselines and
partial correlations (reviewer points 5 + 9)."""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = math.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")

def partial_spearman(x, y, z):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 5:
        return float("nan"), int(ok.sum())
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    rz = np.argsort(np.argsort(z[ok])).astype(float)
    Z = np.column_stack([np.ones(len(rx)), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return spearman(ex, ey), int(ok.sum())

def load_scores(path):
    """long format: mutation, position, wt_aa, mut_aa, assay_name, pred_raw, raw_esm_pllr, dapt_pllr"""
    per_mut = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            m = row["mutation"]
            per_mut[m]["raw_esm_pllr"] = float(row["raw_esm_pllr"])
            per_mut[m]["dapt_pllr"] = float(row["dapt_pllr"])
            per_mut[m][row["assay_name"]] = float(row["pred_raw"])
    return per_mut

def zsum(vals_by_mut, keys):
    out = {}
    for k in keys:
        arr = np.asarray([vals_by_mut[m].get(k, np.nan) for m in vals_by_mut], dtype=float)
        if np.isfinite(arr).sum() < 5:
            continue
        mu, sd = np.nanmean(arr), np.nanstd(arr)
        if sd == 0 or not np.isfinite(sd):
            continue
        out[k] = (arr - mu) / sd
    if not out:
        return None
    stack = np.nansum(np.column_stack(list(out.values())), axis=1)
    return {m: float(v) for m, v in zip(vals_by_mut, stack)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True, help="YYYY-MM-DD")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--weekly", default=str(PROJECT/"output/fitness_forecast/mutation_weekly_frequency.tsv"))
    ap.add_argument("--rare_threshold", type=float, default=0.01)
    ap.add_argument("--test_start_offset_years", type=int, default=1,
                    help="test window starts this many years after the cutoff (the following "
                         "year is the time-validation window, matching the published 2022-12 protocol)")
    ap.add_argument("--test_end_offset_years", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--merged_reference", default=None,
                    help="optional fitness_forecast_merged.tsv to cross-check cutoff features (validation mode)")
    args = ap.parse_args()

    weekly = defaultdict(list)
    with open(args.weekly, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            weekly[row["mutation"]].append((row["week"], float(row["frequency"])))
    for m in weekly:
        weekly[m].sort()

    y0 = int(args.cutoff[:4])
    test_start = f"{y0 + args.test_start_offset_years}{args.cutoff[4:]}"
    test_end = f"{y0 + args.test_end_offset_years}{args.cutoff[4:]}"
    mid = f"{y0 + args.test_start_offset_years + 1}{args.cutoff[4:]}"
    per_mut = load_scores(args.scores)
    muts = [m for m in per_mut if m in weekly]
    feats = {}
    for m in muts:
        traj = weekly[m]
        pre = [f for w, f in traj if w <= args.cutoff]
        post = [(w, f) for w, f in traj if test_start <= w <= test_end]
        if not pre:
            continue
        # mutations unseen in the test window count as test_max = 0 (gain becomes negative),
        # matching the published 2022-12 cohort definition (n=366)
        train_max = max(pre); last = pre[-1]
        test_max = max((f for _, f in post), default=0.0)
        post6 = [f for w, f in post if w <= mid] or [0.0]
        post12 = [f for w, f in post] or [0.0]
        def slope(n):
            sub = pre[-min(n, len(pre)):]
            if len(sub) < 2:
                return float("nan")
            xs = np.arange(len(sub), dtype=float); ys = np.asarray(sub)
            A = np.column_stack([np.ones(len(xs)), xs])
            return float(np.linalg.lstsq(A, ys, rcond=None)[0][1])
        feats[m] = {"train_max": train_max, "cutoff_freq": last,
                    "test_max": test_max, "gain": test_max - train_max,
                    "gain_6m": max(post6) - train_max, "gain_12m": max(post12) - train_max,
                    "growth_4wk": slope(4), "growth_8wk": slope(8), "age_weeks": float(len(pre))}
    rare = [m for m in feats if feats[m]["train_max"] < args.rare_threshold]
    # z-score population = mutations that have both scores and weekly data (matches the
    # original analyze_fitness_forecast.py merged frame, 506 mutations at the 2022-12 cutoff)
    scored = {m: per_mut[m] for m in muts}
    z_fit = zsum(scored, ["ACE2_binding", "RBD_expression"])
    z_full = zsum(scored, ["ACE2_binding", "RBD_expression", "LY_CoV1404_escape"])
    rep = {"cutoff": args.cutoff, "n_scored_mutations": len(muts), "n_rare_cohort": len(rare),
           "rare_threshold": args.rare_threshold,
           "windows": {"train_end": args.cutoff, "test_start": test_start,
                       "test_end": test_end, "second_half_from": mid},
           "escape_in_head": any("LY_CoV1404_escape" in v for v in per_mut.values())}
    scores = {
        "raw_esm_pllr": lambda m: per_mut[m].get("raw_esm_pllr"),
        "dapt_pllr": lambda m: per_mut[m].get("dapt_pllr"),
        "pred_fitness": (lambda m: z_fit.get(m)) if z_fit else None,
        "pred_fitness_plus_escape": (lambda m: z_full.get(m)) if z_full else None,
    }
    for outcome in ["gain", "gain_6m", "gain_12m"]:
        y = np.asarray([feats[m][outcome] for m in rare])
        for name, fn in scores.items():
            if fn is None:
                continue
            x = np.asarray([fn(m) if fn(m) is not None else np.nan for m in rare], dtype=float)
            ok = np.isfinite(x)
            if ok.sum() < 10:
                continue
            rho = spearman(x[ok], y[ok])
            boots = []
            xi, yi = x[ok], y[ok]
            rng = np.random.default_rng(42)
            for _ in range(1000):
                idx = rng.integers(0, len(xi), len(xi))
                boots.append(spearman(xi[idx], yi[idx]))
            boots = [b for b in boots if math.isfinite(b)]
            rep.setdefault("score_vs_outcome", {}).setdefault(outcome, {})[name] = {
                "n": int(ok.sum()), "spearman": round(rho, 4),
                "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}
    # baselines + partial correlations on the full gain
    y = np.asarray([feats[m]["gain"] for m in rare])
    rep["baseline_vs_gain"] = {}
    for b in ["cutoff_freq", "growth_4wk", "growth_8wk", "age_weeks"]:
        zb = np.asarray([feats[m][b] for m in rare], dtype=float)
        rep["baseline_vs_gain"][b] = round(spearman(zb, y), 4)
    rep["partial_vs_gain"] = {}
    for name in ["pred_fitness_plus_escape", "pred_fitness", "dapt_pllr"]:
        fn = scores[name]
        if fn is None:
            continue
        xs = np.asarray([fn(m) if fn(m) is not None else np.nan for m in rare], dtype=float)
        for b in ["growth_8wk", "age_weeks", "cutoff_freq"]:
            zb = np.asarray([feats[m][b] for m in rare], dtype=float)
            rho_p, n = partial_spearman(xs, y, zb)
            rep["partial_vs_gain"][f"{name}|ctrl_{b}"] = {"spearman": round(rho_p, 4), "n": n}
    if args.merged_reference:
        ref = {}
        with open(args.merged_reference, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                ref[row["mutation"]] = row
        diffs = [abs(float(ref[m]["train_max_freq"]) - feats[m]["train_max"])
                 for m in feats if m in ref and ref[m].get("train_max_freq")]
        rep["validation_vs_reference"] = {
            "n_compared": len(diffs),
            "max_abs_train_max_diff": round(max(diffs), 6) if diffs else None}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
