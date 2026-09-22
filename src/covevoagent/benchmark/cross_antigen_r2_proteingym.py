#!/usr/bin/env python
"""G45 R2 — ProteinGym sweep analysis: per-assay and stratified raw vs DAPT PLLR."""
import csv, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
SCORED = ROOT / "output/g46_r2_proteingym/pllr_proteingym.tsv"
OUT = ROOT / "output/g46_r2_proteingym/analysis.json"

VIRUS = {"9INFA", "9HIV1", "ZIKV", "DEN26", "HCVJF", "CXB3N", "AAV2S", "9MAXI", "9FLU", "IAV",
         "HIV1", "HCV", "EBOV", "DENV", "9ENTE", "IBV", "9CALI"}
BACT = {"ECOLI", "ECOLX", "PSEAE", "PSEAI", "BACSU", "STAAU", "LISMN", "NEIME", "CHLTE", "GEOSE",
        "ENTFA", "STRPN", "MYCTU", "VIBCH", "SALTY", "KLEPN", "ACIBA", "THEMA", "DEIRA", "RHOTO",
        "MESOW", "SYNEL", "MYCSM", "CORGL", "MYCGE", "STRCO", "HAEIN", "CAMJE", "BORBU"}
EUK = {"YEAST", "MOUSE", "ARATH", "CHLRE", "DROME", "RAT", "CHICK", "HUMAN", "SACS2", "SCHPO",
       "CANAL", "PLAF7", "TOXGO", "CRYNE", "THETH", "METTH", "HALSA"}


def strata(assay):
    """Organism token = the second underscore field (e.g. A4GRB6_PSEAI_Chen_2020)."""
    toks = assay.split("_")
    if "SARS2" in assay:
        return "SARS-CoV-2"
    org = toks[1] if len(toks) > 1 else ""
    if org in VIRUS:
        return "other_virus"
    if org == "HUMAN":
        return "human"
    if org in BACT:
        return "bacteria"
    if org in EUK:
        return "other_eukaryote"
    return f"unclassified:{org}"


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 10 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def main():
    rows = list(csv.DictReader(open(SCORED), delimiter="\t"))
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    per = {}
    for assay, rs in by.items():
        y = np.array([float(r["dms_score"]) for r in rs])
        raw = np.array([float(r["pllr_raw"]) for r in rs])
        dapt = np.array([float(r["pllr_dapt"]) for r in rs])
        n_pos = len({int(r["position"]) for r in rs})
        per[assay] = {"stratum": strata(assay), "n": len(rs), "n_positions": n_pos,
                      "rho_raw": round(spearman(raw, y), 4),
                      "rho_dapt": round(spearman(dapt, y), 4)}
    res = {"n_assays": len(per), "per_assay": per}
    print(f"{'stratum':18s} {'n_assays':>8s} {'mean rho_raw':>12s} {'mean rho_dapt':>13s} "
          f"{'median raw':>11s} {'pos/neg raw':>12s} {'mean dapt-raw':>13s}")
    for st in sorted({v["stratum"] for v in per.values()}):
        vs = [v for v in per.values() if v["stratum"] == st]
        raw = np.array([v["rho_raw"] for v in vs], float)
        dapt = np.array([v["rho_dapt"] for v in vs], float)
        m = np.isfinite(raw) & np.isfinite(dapt)
        res[st] = {"n_assays": len(vs), "mean_rho_raw": round(float(np.nanmean(raw)), 4),
                   "mean_rho_dapt": round(float(np.nanmean(dapt)), 4),
                   "median_rho_raw": round(float(np.nanmedian(raw)), 4),
                   "n_positive_raw": int((raw > 0).sum()), "n_negative_raw": int((raw < 0).sum()),
                   "mean_dapt_minus_raw": round(float(np.nanmean(dapt - raw)), 4)}
        print(f"{st:18s} {len(vs):8d} {np.nanmean(raw):12.4f} {np.nanmean(dapt):13.4f} "
              f"{np.nanmedian(raw):11.4f} {int((raw>0).sum()):5d}/{int((raw<0).sum()):<6d} "
              f"{np.nanmean(dapt-raw):13.4f}")
    OUT.write_text(json.dumps(res, indent=1))
    print(f"\ntop 8 assays by raw rho:")
    for a, v in sorted(per.items(), key=lambda kv: -(kv[1]["rho_raw"] if np.isfinite(kv[1]["rho_raw"]) else -9))[:8]:
        print(f"   {a:45s} {v['stratum']:16s} raw={v['rho_raw']:+.3f} dapt={v['rho_dapt']:+.3f} n={v['n']}")
    print(f"bottom 5:")
    for a, v in sorted(per.items(), key=lambda kv: (kv[1]["rho_raw"] if np.isfinite(kv[1]["rho_raw"]) else 9))[:5]:
        print(f"   {a:45s} {v['stratum']:16s} raw={v['rho_raw']:+.3f} dapt={v['rho_dapt']:+.3f} n={v['n']}")


if __name__ == "__main__":
    main()
