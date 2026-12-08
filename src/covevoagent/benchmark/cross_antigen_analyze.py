#!/usr/bin/env python
"""G45 R1-R5 — generic analysis for scored PLLR tables.

Reads a scored TSV (g46_pllr_sweep.py output) and, for each (dataset, backbone/group)
and each requested label column, reports Spearman vs each pllr model with a block
bootstrap over positions (B=2000) — positions are the independent unit, not
substitutions.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def block_bootstrap(pos_ids, x, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(pos_ids)
    idx_by_pos = defaultdict(list)
    for i, p in enumerate(pos_ids):
        idx_by_pos[p].append(i)
    out = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = [i for p in pick for i in idx_by_pos[p]]
        out.append(spearman(x[ii], y[ii]))
    out = np.array([o for o in out if np.isfinite(o)])
    if len(out) == 0:
        return {"lo": None, "hi": None, "p_le0": None, "p_ge0": None}
    return {"lo": round(float(np.percentile(out, 2.5)), 4),
            "hi": round(float(np.percentile(out, 97.5)), 4),
            "p_le0": round(float((out <= 0).mean()), 4),
            "p_ge0": round(float((out >= 0).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", required=True, help="comma list of label columns")
    ap.add_argument("--models", default="raw,dapt")
    ap.add_argument("--group-keys", default="dataset,backbone_id")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    models = [s.strip() for s in args.models.split(",") if s.strip()]
    gkeys = [s.strip() for s in args.group_keys.split(",") if s.strip()]

    rows = list(csv.DictReader(open(args.input), delimiter="\t"))
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in gkeys)].append(r)

    result = {}
    for key, rs in buckets.items():
        name = "|".join(key)
        entry = {"n_rows": len(rs), "n_positions": len({r["position"] for r in rs})}
        for lab in labels:
            sub = [r for r in rs if r.get(lab, "") not in ("", "NA", "nan")]
            x_pos = [int(r["position"]) for r in sub]
            entry[f"n_labelled_{lab}"] = len(sub)
            for m in models:
                y = [float(r[f"pllr_{m}"]) for r in sub]
                lab_v = [float(r[lab]) for r in sub]
                rho = spearman(y, lab_v)
                ci = (block_bootstrap(x_pos, np.array(y), np.array(lab_v), B=args.bootstrap)
                      if len(sub) >= 20 else {"lo": None, "hi": None, "p_le0": None, "p_ge0": None})
                entry[f"{lab}__{m}"] = {"rho": None if not np.isfinite(rho) else round(rho, 4),
                                        "n": len(sub), **ci}
        result[name] = entry
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    for name, e in result.items():
        print(f"== {name}  rows={e['n_rows']} positions={e['n_positions']}")
        for lab in labels:
            for m in models:
                d = e.get(f"{lab}__{m}")
                if d:
                    print(f"   {lab:14s} {m:5s} rho={d['rho']} n={d['n']} "
                          f"CI[{d['lo']},{d['hi']}] P(<=0)={d['p_le0']}")


if __name__ == "__main__":
    main()
