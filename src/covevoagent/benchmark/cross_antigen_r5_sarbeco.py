#!/usr/bin/env python
"""G45 R5 — backbone radius (Q1) and reference-frame transfer (Q2).

Q1: per backbone, Spearman(site PLLR, that backbone's own huACE2 / expression),
    with a block bootstrap over the six scanned positions (B=2000).
Q2: the same statistic computed against the three reference-frame variants the
    upstream table supplies (own-backbone delta, ancestral-Sarbecovirus-referenced
    delta, SARS-CoV-2-referenced delta) — the cross-antigen analogue of G34/G40-A2.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
SCORED = ROOT / "output/g46_r5_sarbeco/pllr_sarbeco.tsv"
OUT = ROOT / "output/g46_r5_sarbeco/analysis.json"
NUM = ("huACE2", "expression", "huACE2_delta", "huACE2_delta_ancSarb", "huACE2_delta_SARS2")


def sp(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def boot(pos, x, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(pos)
    by = defaultdict(list)
    for i, p in enumerate(pos):
        by[p].append(i)
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = [i for p in pick for i in by[p]]
        vals.append(sp(x[ii], y[ii]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    if len(vals) == 0:
        return (None, None, None)
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4),
            round(float((vals <= 0).mean()), 4))


def main():
    rows = list(csv.DictReader(open(SCORED), delimiter="\t"))
    by = defaultdict(list)
    for r in rows:
        by[r["backbone_id"]].append(r)
    res = {}
    for t, rs in sorted(by.items(), key=lambda kv: -float(kv[1][0]["pct_id_sars2"])):
        pos = np.array([int(r["position"]) for r in rs])
        entry = {"pct_id_sars2": float(rs[0]["pct_id_sars2"]), "n_rows": len(rs),
                 "n_positions": int(len(set(pos))), "group_ancestral": rs[0]["group_ancestral"]}
        for m in ("raw", "dapt"):
            entry[f"pllr_{m}_mean"] = round(float(np.mean([float(r[f"pllr_{m}"]) for r in rs])), 3)
        for lab in NUM:
            sub = [r for r in rs if r[lab] not in ("", "NA")]
            if len(sub) < 20:
                entry[f"{lab}__n"] = len(sub)
                continue
            p = np.array([int(r["position"]) for r in sub])
            xs_raw = np.array([float(r["pllr_raw"]) for r in sub])
            xs_dapt = np.array([float(r["pllr_dapt"]) for r in sub])
            y = np.array([float(r[lab]) for r in sub])
            lo, hi, ple0 = boot(p, xs_raw, y)
            entry[f"{lab}__raw"] = {"rho": round(sp(xs_raw, y), 4), "n": len(sub),
                                    "n_positions": int(len(set(p))),
                                    "ci": [lo, hi], "p_le0": ple0}
            entry[f"{lab}__dapt"] = {"rho": round(sp(xs_dapt, y), 4), "n": len(sub)}
        res[t] = entry
    OUT.write_text(json.dumps(res, indent=1))

    hdr = f"{'backbone':26s} {'id%':>5s} {'n':>4s} {'pos':>3s} | {'huACE2 raw':>17s} {'huACE2 dapt':>11s} | {'delta raw':>9s} {'ancSarb':>8s} {'SARS2':>7s} | {'expr raw':>8s}"
    print(hdr)
    for t, e in res.items():
        g = lambda k: (e.get(k) or {}).get("rho")
        ci = (e.get("huACE2__raw") or {}).get("ci")
        cis = f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci and ci[0] is not None else "n/a"
        print(f"{t:26s} {e['pct_id_sars2']:5.1f} {e['n_rows']:4d} {e['n_positions']:3d} | "
              f"{str(g('huACE2__raw')):>7s} {cis:>17s} {str(g('huACE2__dapt')):>11s} | "
              f"{str(g('huACE2_delta__raw')):>9s} {str(g('huACE2_delta_ancSarb__raw')):>8s} "
              f"{str(g('huACE2_delta_SARS2__raw')):>7s} | {str(g('expression__raw')):>8s}")
    ids = np.array([e["pct_id_sars2"] for e in res.values()])
    for key in ("huACE2__raw", "huACE2__dapt"):
        rr = np.array([(e.get(key) or {}).get("rho") or np.nan for e in res.values()], float)
        m = np.isfinite(rr)
        print(f"trend spearman(identity, {key}) = {sp(ids[m], rr[m]):+.3f} over {m.sum()} backbones; "
              f"mean rho = {np.nanmean(rr):+.4f}")
    raw = np.array([(e.get("huACE2__raw") or {}).get("rho") or np.nan for e in res.values()], float)
    dapt = np.array([(e.get("huACE2__dapt") or {}).get("rho") or np.nan for e in res.values()], float)
    d = dapt - raw
    print(f"DAPT - raw per backbone: mean {np.nanmean(d):+.4f}; "
          f"at id>=89.6% (n=3): {np.nanmean(d[ids >= 89.6]):+.4f}; at id<89.6% (n=11): {np.nanmean(d[ids < 89.6]):+.4f}")


if __name__ == "__main__":
    main()
