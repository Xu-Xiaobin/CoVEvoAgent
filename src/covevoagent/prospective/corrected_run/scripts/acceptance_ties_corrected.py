# CORRECTED-INPUT COPY of full_export/scripts/acceptance_ties.py (manifest roots redirected)
#!/usr/bin/env python
"""Acceptance part 3 — is "DAPT PLLR beats the prevalence baseline on rank correlation"
a real effect or a tie artefact of the coarse prevalence table?

Spearman with average ranks is capped when a ranking has large tied groups, and the
prevalence baseline is exactly such a ranking (many candidates last seen at frequency 0
in the train era). Checks: tie structure; rho with ties removed; rho on the untied
subset; a tie-free discrimination metric (AUC for the >=1% outcome) on both samples;
and the same block bootstrap on the THIN first-pass batch for an apples-to-apples delta.
"""
import csv, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

FE = Path((str(paths.output_dir() / "prospective/corrected_run") + '/full_export'))
MANIFESTS = {"full": (FE / "g16" / "batch_manifest.tsv", "2025-07-10"),
             "thin": (Path((str(paths.output_dir() / "prospective/corrected_run") + '/g16/batch_manifest.tsv')), "2025-07-10")}
G11 = Path((str(paths.output_dir()) + '/fitness_forecast/fitness_forecast_merged.tsv'))
OUT = FE / "acceptance"
HIT, PHI, B, SEED = 0.01, 0.9, 2000, 20260914
RANK = {"v3_composite": "pred_fitness_plus_escape", "v3_fitness": "pred_fitness",
        "dapt_pllr": "dapt_pllr", "prevalence_last": "last_train_freq",
        "prevalence_max": "train_max_freq"}


def window_rows(path, start):
    out = []
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["collection_date"] >= start:
                r["muts"] = [m for m in r["mutations"].split(";") if m]
                out.append(r)
    return out


def cooc_blocks(cands, rows, phi_thr=PHI):
    idx = {m: i for i, m in enumerate(cands)}
    X = np.zeros((len(rows), len(cands)), np.float32)
    for i, r in enumerate(rows):
        for m in r["muts"]:
            j = idx.get(m)
            if j is not None:
                X[i, j] = 1.0
    C = X.T @ X
    n = X.shape[0]
    p = X.mean(axis=0)
    den = np.sqrt(np.outer(p * (1 - p), p * (1 - p)))
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.nan_to_num((C / n - np.outer(p, p)) / den, nan=0.0)
    parent = list(range(len(cands)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            if phi[i, j] >= phi_thr:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    g = defaultdict(list)
    for i in range(len(cands)):
        g[find(i)].append(i)
    return [sorted(v) for v in g.values()]


def auc(score, hit):
    """Mann-Whitney AUC with 0.5 credit for ties."""
    pos, neg = score[hit], score[~hit]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), float)
    ranks[order] = np.arange(1, len(order) + 1)
    s = np.concatenate([pos, neg])
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def analyse(tag):
    path, start = MANIFESTS[tag]
    rows = window_rows(path, start)
    g11 = {r["mutation"]: {k: float(r[k] or 0) for k in set(RANK.values())} for r in csv.DictReader(open(G11), delimiter="\t")}
    cands = list(g11)
    n = len(rows)
    cnt = Counter(m for r in rows for m in r["muts"])
    obs = np.array([cnt.get(m, 0) / n for m in cands])
    hit = obs >= HIT
    sc = {k: np.array([g11[m][k] for m in cands]) for k in RANK.values()}
    bl = cooc_blocks(cands, rows)
    rng = np.random.default_rng(SEED)
    d = defaultdict(list)
    nbl = len(bl)
    for _ in range(B):
        sel = np.concatenate([bl[i] for i in rng.integers(0, nbl, nbl)])
        o = obs[sel]
        rs = {k: float(spearmanr(sc[k][sel], o).statistic) for k in RANK.values()}
        for k, v in rs.items():
            d[k].append(v)
        d["delta_dapt_prev"].append(rs["dapt_pllr"] - rs["last_train_freq"])
        d["delta_v3_prev"].append(rs["pred_fitness_plus_escape"] - rs["last_train_freq"])
    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    ties = {k: {"distinct": int(len(np.unique(sc[k]))), "modal_count": int(Counter(sc[k]).most_common(1)[0][1]),
                "zeros": int((sc[k] == 0).sum())} for k in RANK.values()}
    # rho restricted to the subset where the prevalence ranking has no ties
    keep = np.ones(len(cands), bool)
    for k in ("last_train_freq", "train_max_freq"):
        v = sc[k]
        keep &= np.array([list(v).count(x) == 1 for x in v])
    sub = {k: float(spearmanr(sc[k][keep], obs[keep]).statistic) for k in RANK.values()}
    return {"batch": tag, "n_window_sequences": n, "n_hits": int(hit.sum()), "n_blocks": len(bl),
            "effective_n": float(len(cands) ** 2 / sum(len(b) ** 2 for b in bl)),
            "rho": {k: float(spearmanr(sc[k], obs).statistic) for k in RANK.values()},
            "rho_ci": {k: ci(d[k]) for k in RANK.values()},
            "auc_hit": {k: auc(sc[k], hit) for k in RANK.values()},
            "delta_dapt_minus_prevalence": {"point": float(spearmanr(sc["dapt_pllr"], obs).statistic - spearmanr(sc["last_train_freq"], obs).statistic),
                                            "ci": ci(d["delta_dapt_prev"])},
            "delta_v3_minus_prevalence": {"point": float(spearmanr(sc["pred_fitness_plus_escape"], obs).statistic - spearmanr(sc["last_train_freq"], obs).statistic),
                                          "ci": ci(d["delta_v3_prev"])},
            "tie_structure": ties,
            "n_untied_subset": int(keep.sum()),
            "rho_on_untied_subset": sub}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {t: analyse(t) for t in MANIFESTS}
    (OUT / "acceptance_ties.json").write_text(json.dumps(res, indent=1))
    for t in MANIFESTS:
        r = res[t]
        print(f"\n===== {t}: {r['n_window_sequences']:,} seqs | {r['n_hits']} hits | "
              f"blocks {r['n_blocks']} | eff n {r['effective_n']:.1f} | untied subset {r['n_untied_subset']}")
        print(f"{'ranking':<18}{'rho':>8}{'95% CI':>22}{'AUC(hit)':>10}")
        for disp, col in RANK.items():
            lo, hi = r["rho_ci"][col]
            print(f"{disp:<18}{r['rho'][col]:>8.3f}   [{lo:>6.3f}, {hi:>6.3f}]   {r['auc_hit'][col]:>8.3f}")
        d = r["delta_dapt_minus_prevalence"]; dv = r["delta_v3_minus_prevalence"]
        print(f"  delta(dapt - prevalence)      {d['point']:+.3f}  [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
        print(f"  delta(v3composite - prevalence) {dv['point']:+.3f}  [{dv['ci'][0]:+.3f}, {dv['ci'][1]:+.3f}]")
        print(f"  tie structure: " + "; ".join(f"{k}: {v['distinct']} distinct, {v['zeros']} zeros, modal {v['modal_count']}" for k, v in r["tie_structure"].items()))
        print(f"  rho on the {r['n_untied_subset']}-mutation untied subset: " +
              ", ".join(f"{disp}={r['rho_on_untied_subset'][col]:.3f}" for disp, col in RANK.items()))


if __name__ == "__main__":
    main()
