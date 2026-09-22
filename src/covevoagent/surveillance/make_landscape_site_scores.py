#!/usr/bin/env python
"""Site-level aggregates for the Fig 2f structure sub-panel (2026-09-02).

Aggregates the 552 train-era mutations (fitness_forecast_merged.tsv) per RBD
position: max predicted fitness (v3 composite + escape), max realized gain,
mutation count and highlight flags (JN.1-defining / legacy sites).

Output -> esm_ft/esm_rbd_dapt/output/fitness_forecast/site_scores.json
Used by the figure designer to map site-level scores onto the RBD structure
(7MM0.pdb, bebtelovimab-RBD complex) with spheres.
"""
import csv
import json
from pathlib import Path
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
SRC = ROOT / "output/fitness_forecast/fitness_forecast_merged.tsv"
OUT = ROOT / "output/fitness_forecast/site_scores.json"

JN1_SITES = {"I332V", "L452W", "V445H", "N450D"}
LEGACY_SITES = {"N501Y", "E484K"}


def main():
    sites = {}
    with open(SRC) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m = r["mutation"]
            wt, mut = m[0], m[-1]
            pos = int(m[1:-1])
            pred = float(r["pred_fitness_plus_escape"])
            gain = float(r["gain"])
            s = sites.setdefault(pos, {"wt_aa": wt, "mutations": [], "max_pred_fitness_plus_escape": None,
                                       "max_gain": None, "n_mutations": 0})
            s["mutations"].append(m)
            s["n_mutations"] += 1
            if s["max_pred_fitness_plus_escape"] is None or pred > s["max_pred_fitness_plus_escape"]:
                s["max_pred_fitness_plus_escape"] = pred
            if s["max_gain"] is None or gain > s["max_gain"]:
                s["max_gain"] = gain
    out = {}
    for pos, s in sorted(sites.items()):
        flags = []
        for m in s["mutations"]:
            if m in JN1_SITES:
                flags.append("jn1_defining")
            if m in LEGACY_SITES:
                flags.append("legacy")
        s["flags"] = sorted(set(flags))
        out[str(pos)] = {k: s[k] for k in ("wt_aa", "max_pred_fitness_plus_escape", "max_gain", "n_mutations", "flags")}
    summary = {"n_positions": len(out), "n_mutations": sum(v["n_mutations"] for v in out.values()),
               "jn1_sites": sorted(JN1_SITES), "legacy_sites": sorted(LEGACY_SITES),
               "structure": "7MM0.pdb (bebtelovimab-RBD complex); RBD chain per file; antibody Fv optional context surface"}
    OUT.write_text(json.dumps({"summary": summary, "sites": out}, indent=1))
    print("wrote ->", OUT)
    print("positions:", summary["n_positions"], "| mutations:", summary["n_mutations"])


if __name__ == "__main__":
    main()
