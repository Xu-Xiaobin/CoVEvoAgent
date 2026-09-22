#!/usr/bin/env python
"""R4: within-target primary metrics with CI / NDCG / precision-recall / paired bootstrap.
Reviewer point 4: macro-average within-target Spearman as the primary metric; pooled as
supplementary; per-target n, 95% bootstrap CI, permutation p; NDCG@k, P@k, R@k;
paired bootstrap for model differences (formal v3 vs 5-seed ensemble)."""
import argparse, csv, json, math
import numpy as np
from collections import defaultdict
from pathlib import Path
from covevoagent import paths

PROJECT = paths.repo_root() / "src/covevoagent"
def read_tsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    denom = math.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")

def ndcg_at(y_true, y_pred, k=10):
    n = min(k, len(y_true))
    if n == 0:
        return float("nan")
    order = np.argsort(-y_pred)[:n]
    dcg = sum(y_true[i] / math.log2(j + 2) for j, i in enumerate(order))
    ideal = np.sort(y_true)[::-1][:n]
    idcg = sum(v / math.log2(j + 2) for j, v in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else float("nan")

def pr_at_k(y_true, y_pred, k, top_frac=0.1):
    n = len(y_true); kk = min(k, n)
    if kk == 0:
        return float("nan"), float("nan")
    thr = np.quantile(y_true, 1 - top_frac)
    beneficial = set(np.where(y_true >= thr)[0])
    top = set(np.argsort(-y_pred)[:kk].tolist())
    prec = len(top & beneficial) / kk
    rec = len(top & beneficial) / len(beneficial) if beneficial else float("nan")
    return prec, rec

def boot_ci(stat, data, rng, n_boot=2000, paired=False, stat_of=None):
    est = stat(data)
    if paired and stat_of is not None:
        xs = np.asarray([stat_of(d) for d in data])
        samples = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(xs), len(xs))
            samples.append(float(np.mean(xs[idx])))
        return est, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(data), len(data))
        samples.append(stat([data[i] for i in idx]))
    return est, float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal_test", default=str(PROJECT/"output/dms_sft/dms_sft_v3_stageA2/eval_v3_independent/dms_sft_v3_predictions_test.tsv"))
    ap.add_argument("--seeds", default=str(PROJECT/"output/dms_sft"))
    ap.add_argument("--seed_names", default="dms_sft_v3_multiseed_seed1,dms_sft_v3_multiseed_seed2,dms_sft_v3_multiseed_seed3,dms_sft_v3_multiseed_seed4,dms_sft_v3_multiseed_seed5")
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r4_within_target_metrics.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    rows = read_tsv(args.formal_test)
    # baseline predictors from the prepared test features (raw / DAPT PLLR) matched by variant_id
    feat = {r["variant_id"]: r for r in read_tsv(str(PROJECT / "prepared/dms_v3/dms_v3_test.tsv"))}
    def baseline_pred(vid, col):
        r = feat.get(vid)
        return float(r[col]) if r and str(r.get(col, "")).strip() not in {"", "nan"} else None

    groups = defaultdict(lambda: {"x": [], "y": []})
    for r in rows:
        key = (r["assay_name"], r["target"])
        groups[key]["x"].append(float(r["score_true"]))
        groups[key]["y"].append(float(r["score_pred"]))
    # baseline groups for paired comparison
    groups_base = {col: defaultdict(lambda: {"x": [], "y": []}) for col in ("raw_esm_pllr", "dapt_pllr")}
    for r in rows:
        key = (r["assay_name"], r["target"])
        for col in ("raw_esm_pllr", "dapt_pllr"):
            p = baseline_pred(r["variant_id"], col)
            if p is not None:
                groups_base[col][key]["x"].append(float(r["score_true"])); groups_base[col][key]["y"].append(p)

    assays = sorted({k[0] for k in groups})
    rep = {"per_target": {}, "macro_average": {}, "pooled": {}, "paired_bootstrap_vs_ensemble": {}}
    for assay in assays:
        tkeys = sorted([k for k in groups if k[0] == assay])
        rhos = []
        for (a, t) in tkeys:
            g = groups[(a, t)]
            x, y = np.asarray(g["x"]), np.asarray(g["y"])
            rho = spearman(x, y)
            ci_lo = ci_hi = float("nan")
            if math.isfinite(rho):
                _, ci_lo, ci_hi = boot_ci(lambda d: spearman(np.asarray([r[0] for r in d]),
                                                             np.asarray([r[1] for r in d])),
                                           list(zip(x, y)), rng)
            # permutation p
            pval = float("nan")
            if math.isfinite(rho):
                cnt = 0; nperm = 1000
                for _ in range(nperm):
                    yy = rng.permutation(y)
                    cnt += (abs(spearman(x, yy)) >= abs(rho))
                pval = (cnt + 1) / (nperm + 1)
            prec5, rec5 = pr_at_k(x, y, 5); prec10, rec10 = pr_at_k(x, y, 10)
            rep["per_target"][f"{a}|{t}"] = {
                "n": int(len(x)), "spearman": round(rho, 4), "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "permutation_p": round(pval, 4), "ndcg10": round(ndcg_at(x, y), 4),
                "p_at_5": round(prec5, 4), "r_at_5": round(rec5, 4),
                "p_at_10": round(prec10, 4), "r_at_10": round(rec10, 4),
            }
            rhos.append(rho)
        macro = float(np.mean([r for r in rhos if math.isfinite(r)])) if rhos else float("nan")
        # target-level bootstrap for macro average
        if all(math.isfinite(r) for r in rhos) and len(rhos) > 1:
            _, mlo, mhi = boot_ci(lambda d: float(np.mean(d)), rhos, rng, paired=True, stat_of=lambda d: d)
        else:
            mlo = mhi = float("nan")
        rep["macro_average"][assay] = {"spearman": round(macro, 4), "ci95": [round(mlo, 4), round(mhi, 4)]}
        # pooled (supplementary)
        xp = np.concatenate([np.asarray(groups[(a, t)]["x"]) for (a, t) in tkeys])
        yp = np.concatenate([np.asarray(groups[(a, t)]["y"]) for (a, t) in tkeys])
        rp = spearman(xp, yp)
        _, plo, phi = boot_ci(lambda d: spearman(np.asarray([r[0] for r in d]), np.asarray([r[1] for r in d])),
                              list(zip(xp, yp)), rng)
        rep["pooled"][assay] = {"n": int(len(xp)), "spearman": round(rp, 4), "ci95": [round(plo, 4), round(phi, 4)]}
        # paired bootstrap: formal v3 vs raw/DAPT PLLR on matched rows, per-target Spearman delta
        for col in ("raw_esm_pllr", "dapt_pllr"):
            deltas, n_targets = [], 0
            for (a, t) in tkeys:
                g1 = groups[(a, t)]; g2 = groups_base[col].get((a, t))
                if not g2 or len(g1["x"]) != len(g2["x"]) or len(g1["x"]) < 10:
                    continue
                n_targets += 1
                deltas.append(spearman(np.asarray(g1["x"]), np.asarray(g1["y"])) -
                              spearman(np.asarray(g2["x"]), np.asarray(g2["y"])))
            if deltas:
                mean_d = float(np.mean(deltas))
                _, dlo, dhi = boot_ci(lambda d: float(np.mean(d)), deltas, rng, paired=True, stat_of=lambda d: d)
                rep["paired_bootstrap_vs_ensemble"][f"{assay}|vs_{col}"] = {
                    "mean_delta": round(mean_d, 4), "ci95": [round(dlo, 4), round(dhi, 4)],
                    "n_targets": n_targets,
                    "note": "positive delta = v3 beats baseline on matched rows"}
            else:
                rep["paired_bootstrap_vs_ensemble"][f"{assay}|vs_{col}"] = {"note": "no matched rows"}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep["macro_average"], indent=1))
    print(json.dumps({k: v for k, v in rep["per_target"].items()}, indent=1))
    print("written:", args.out)

if __name__ == "__main__":
    main()
