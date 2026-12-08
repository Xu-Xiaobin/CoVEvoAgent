#!/usr/bin/env python
"""R5: epidemiological baselines + incremental value test + lineage/trajectory-block
bootstrap for the emergence cohort (reviewer point 5)."""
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
    """Rank-based partial correlation of x,y controlling z (OLS on ranks)."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 5:
        return float("nan"), len(x)
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    rz = np.argsort(np.argsort(z)).astype(float)
    Z = np.column_stack([np.ones(len(rx)), rz])
    bx = np.linalg.lstsq(Z, rx, rcond=None)[0]; by = np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex, ey = rx - Z @ bx, ry - Z @ by
    return spearman(ex, ey), len(x)

def read_tsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=str(PROJECT/"output/fitness_forecast/fitness_forecast_merged.tsv"))
    ap.add_argument("--weekly", default=str(PROJECT/"output/fitness_forecast/mutation_weekly_frequency.tsv"))
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r5_epi_baselines.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(2024)

    merged = read_tsv(args.merged)
    weekly = read_tsv(args.weekly)
    by_mut = defaultdict(list)
    for r in weekly:
        w = r["week"]
        if w <= "2022-12-31":
            by_mut[r["mutation"]].append((w, float(r["frequency"])))
    for m in by_mut:
        by_mut[m].sort()

    def growth(m, weeks_back):
        traj = by_mut.get(m, [])
        if len(traj) < 2:
            return float("nan")
        sub = traj[-min(weeks_back, len(traj)):]
        if len(sub) < 2:
            return float("nan")
        xs = np.arange(len(sub), dtype=float); ys = np.asarray([f for _, f in sub])
        A = np.column_stack([np.ones(len(xs)), xs])
        beta = np.linalg.lstsq(A, ys, rcond=None)[0]
        return float(beta[1])

    def age_weeks(m):
        traj = by_mut.get(m, [])
        return float(len(traj)) if traj else float("nan")

    rows = []
    for r in merged:
        mut = r["mutation"]
        try:
            train_max = float(r["train_max_freq"])
        except ValueError:
            continue
        if train_max >= 0.01:
            continue  # rare cohort: train_max < 1%
        try:
            gain = float(r["gain"])
        except ValueError:
            continue
        rows.append({
            "mutation": mut,
            "cutoff_freq": float(r.get("last_train_freq") or 0) or 0.0,
            "growth_4wk": growth(mut, 4), "growth_8wk": growth(mut, 8),
            "age_weeks": age_weeks(mut),
            "gain": gain,
            "dapt_pllr": float(r.get("dapt_pllr") or 0) or 0.0,
            "pred_fitness": float(r.get("pred_fitness") or 0) or 0.0,
            "pred_fitness_plus_escape": float(r.get("pred_fitness_plus_escape") or 0) or 0.0,
        })
    n = len(rows)
    gain = np.asarray([r["gain"] for r in rows])

    def col(key):
        return np.asarray([r[key] for r in rows], dtype=float)

    baselines = ["cutoff_freq", "growth_4wk", "growth_8wk", "age_weeks"]
    models = ["dapt_pllr", "pred_fitness", "pred_fitness_plus_escape"]
    rep = {"n_rare_cohort": n}
    rep["baseline_vs_gain"] = {}
    for b in baselines:
        v = col(b)
        rho = spearman(v, gain)
        ok = np.isfinite(v)
        _, lo, hi = np.percentile, None, None
        boots = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            boots.append(spearman(v[idx], gain[idx]))
        boots = [b_ for b_ in boots if math.isfinite(b_)]
        rep["baseline_vs_gain"][b] = {"spearman": round(rho, 4),
                                      "ci95": [round(float(np.percentile(boots, 2.5)), 4),
                                               round(float(np.percentile(boots, 97.5)), 4)]}
    rep["model_vs_gain"] = {}
    for m in models:
        v = col(m)
        rho = spearman(v, gain)
        boots = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            boots.append(spearman(v[idx], gain[idx]))
        boots = [b_ for b_ in boots if math.isfinite(b_)]
        rep["model_vs_gain"][m] = {"spearman": round(rho, 4),
                                   "ci95": [round(float(np.percentile(boots, 2.5)), 4),
                                            round(float(np.percentile(boots, 97.5)), 4)]}
    # incremental: model vs gain controlling each baseline (partial Spearman)
    rep["partial_controlling"] = {}
    for m in ["pred_fitness_plus_escape", "pred_fitness", "dapt_pllr"]:
        for b in baselines:
            rho_p, nn = partial_spearman(col(m), gain, col(b))
            rep["partial_controlling"][f"{m}|ctrl_{b}"] = {"spearman": round(rho_p, 4), "n": nn}
    # trajectory-correlation blocks (proxy for lineage blocks): hierarchical-ish greedy blocks
    traj = {}
    for r in rows:
        t = [f for _, f in by_mut.get(r["mutation"], [])]
        if len(t) >= 8:
            traj[r["mutation"]] = np.asarray(t[-16:])
    muts = list(traj)
    blocks = []
    used = set()
    for m in muts:
        if m in used:
            continue
        block = [m]; used.add(m)
        for m2 in muts:
            if m2 in used or len(traj[m]) != len(traj[m2]):
                continue
            rho = spearman(traj[m], traj[m2])
            if math.isfinite(rho) and rho > 0.8:
                block.append(m2); used.add(m2)
        blocks.append(block)
    name_to_block = {m: i for i, b in enumerate(blocks) for m in b}
    single = sum(1 for b in blocks if len(b) == 1)
    # block bootstrap of model-vs-gain Spearman (resample trajectory blocks)
    bm = "pred_fitness_plus_escape"
    bvals = col(bm)
    block_indices = [[i for i in range(n) if rows[i]["mutation"] in b_] for b_ in blocks]
    boot_rhos = []
    for _ in range(2000):
        idx = []
        for _b in range(len(blocks)):
            idx.extend(block_indices[rng.integers(0, len(blocks))])
        idx = np.asarray(idx, dtype=int)
        if len(idx) >= 10:
            boot_rhos.append(spearman(bvals[idx], gain[idx]))
    boot_rhos = [b_ for b_ in boot_rhos if math.isfinite(b_)]
    rep["block_bootstrap"] = {
        "n_blocks": len(blocks), "n_single_mutation_blocks": single,
        "spearman_ci95": [round(float(np.percentile(boot_rhos, 2.5)), 4),
                          round(float(np.percentile(boot_rhos, 97.5)), 4)],
        "note": "blocks = mutations with weekly-trajectory correlation > 0.8 (proxy for lineage co-carriage); block-resampled CI for model-vs-gain Spearman."}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print("n_rare:", n)
    print(json.dumps(rep["baseline_vs_gain"], indent=1))
    print(json.dumps(rep["model_vs_gain"], indent=1))
    print(json.dumps(rep["partial_controlling"], indent=1))
    print(json.dumps(rep["block_bootstrap"], indent=1))
    print("written:", args.out)

if __name__ == "__main__":
    main()
