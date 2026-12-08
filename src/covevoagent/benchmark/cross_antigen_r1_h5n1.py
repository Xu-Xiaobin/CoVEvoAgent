#!/usr/bin/env python
"""G45 R1 (part 2) — per-selection reagent axis on H5N1 HA.

Joins every per-selection escape table from the upstream repository with the
already-computed site PLLR (no re-scoring) and reports, per selection,
Spearman(PLLR, escape) with a block bootstrap over positions.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from covevoagent import paths

OV = paths.data_dir() / "benchmark/other_virus"
SCORED = paths.output_dir() / "g46_r1_h5n1/pllr_h5n1.tsv"
OUT = paths.output_dir() / "g46_r1_h5n1/per_selection.json"

SELECTION_FILES = {
    # file -> (reagent class, note)
    "h5_crowe_per_sel.csv": ("mAb", "Crowe set"),
    "h5_vrc_per_sel.csv": ("mAb", "VRC set"),
    "h5_cattle_per_sel.csv": ("serum", "cattle"),
    "h5_mouse_per_sel.csv": ("serum", "mRNA-vaccine mouse"),
    "h5_per_selection_escape.csv": ("serum", "species sera (upstream aggregate arm)"),
}


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def block_boot(pos, x, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(pos)
    by = defaultdict(list)
    for i, p in enumerate(pos):
        by[p].append(i)
    vals = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ii = [i for p in pick for i in by[p]]
        vals.append(spearman(x[ii], y[ii]))
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4),
            round(float((vals <= 0).mean()), 4)) if len(vals) else (None, None, None)


def main():
    scored = {}
    for r in csv.DictReader(open(SCORED), delimiter="\t"):
        scored[(r["h5_site"], r["wt_aa"], r["mut_aa"])] = (
            float(r["pllr_raw"]), float(r["pllr_dapt"]), int(r["position"]))
    out = {}
    for fname, (cls, note) in SELECTION_FILES.items():
        p = OV / fname
        if not p.exists():
            continue
        per = defaultdict(list)
        for r in csv.DictReader(open(p)):
            key = (r["site"], r["wildtype"], r["mutant"])
            if r["escape"] in ("", "NA") or key not in scored:
                continue
            raw, dapt, pos = scored[key]
            per[r["antibody"]].append((pos, raw, dapt, float(r["escape"])))
        for ab, rows in per.items():
            pos = np.array([r[0] for r in rows]); raw = np.array([r[1] for r in rows])
            dapt = np.array([r[2] for r in rows]); esc = np.array([r[3] for r in rows])
            rho = spearman(raw, esc); lo, hi, ple0 = block_boot(pos, raw, esc)
            rho_d = spearman(dapt, esc)
            out[f"{cls}|{note}|{ab}"] = {
                "class": cls, "note": note, "selection": ab, "n": len(rows),
                "n_positions": int(len(set(pos))),
                "rho_raw": round(rho, 4), "ci_raw": [lo, hi], "p_le0_raw": ple0,
                "rho_dapt": round(rho_d, 4)}
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT).write_text(json.dumps(out, indent=1))
    print(f"{'class':6s} {'selection':18s} {'n':>6s} {'rho_raw':>8s} {'CI':>20s} {'rho_dapt':>9s}")
    for k, v in sorted(out.items(), key=lambda kv: (kv[1]["class"], -kv[1]["rho_raw"])):
        print(f"{v['class']:6s} {v['selection']:18s} {v['n']:6d} {v['rho_raw']:+8.4f} "
              f"[{v['ci_raw'][0]:+.3f},{v['ci_raw'][1]:+.3f}] {v['rho_dapt']:+9.4f}")
    for cls in ("mAb", "serum"):
        vs = [v for v in out.values() if v["class"] == cls]
        if vs:
            pos = sum(1 for v in vs if v["rho_raw"] > 0)
            print(f"  {cls}: n_selections={len(vs)} positive={pos} "
                  f"mean_rho={np.mean([v['rho_raw'] for v in vs]):+.4f} "
                  f"range=({min(v['rho_raw'] for v in vs):+.3f},{max(v['rho_raw'] for v in vs):+.3f})")


if __name__ == "__main__":
    main()
