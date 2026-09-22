#!/usr/bin/env python
"""R1a: Audit the provenance of label-derived site priors across splits (reviewer point 1)."""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path
from covevoagent import paths

PRIOR_COLS = ("is_key_escape_site", "site_total_escape", "site_max_escape")
PROJECT = paths.repo_root() / "src/covevoagent"
def read_tsv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standardized", default=str(PROJECT/"prepared/dms_v2/dms_v2_standardized_raw.tsv"))
    ap.add_argument("--split_dir", default=str(PROJECT/"prepared/dms_v2/position_holdout"))
    ap.add_argument("--multiseed_dir", default=str(PROJECT/"prepared/dms_v3_multiseed"))
    ap.add_argument("--out", default=str(PROJECT/"output/reviewer_response/r1a_site_prior_audit.json"))
    args = ap.parse_args()

    std = read_tsv(args.standardized)
    rep = {"n_rows": len(std)}
    # per-position prior values computed over the FULL matrix (all rows at the position)
    by_pos = defaultdict(lambda: {"n": 0, "prior_vals": defaultdict(list), "escape_rows": 0})
    for r in std:
        if r.get("assay_name") == "LY_CoV1404_escape":
            p = r["position"]
            by_pos[p]["escape_rows"] += 1
            for c in PRIOR_COLS:
                v = str(r.get(c) or "").strip().lower()
                if v in {"true", "yes", "1"}:
                    by_pos[p]["prior_vals"][c].append(1.0)
                elif v in {"false", "no", "0", ""}:
                    by_pos[p]["prior_vals"][c].append(0.0)
                else:
                    by_pos[p]["prior_vals"][c].append(float(v))
    # a position's prior == aggregate of its own rows (full-matrix leakage check)
    leak_positions = 0
    for p, d in by_pos.items():
        for c in PRIOR_COLS:
            vals = sorted(set(round(v, 6) for v in d["prior_vals"][c]))
            if len(vals) > 1:
                leak_positions += 1  # per-position prior varies across rows (e.g. site_max)
    rep["n_escape_positions"] = len(by_pos)
    rep["positions_with_row_varying_prior"] = leak_positions

    # per-split audit
    split_report = {}
    sd = Path(args.split_dir)
    split_files = {p.name: p for p in sd.rglob("*.tsv")}
    for name, path in sorted(split_files.items()):
        rows = read_tsv(path)
        esc = [r for r in rows if r.get("assay_name") == "LY_CoV1404_escape"]
        nz = sum(1 for r in esc if float(r.get("site_total_escape") or 0) != 0)
        test_pos = sorted({r["position"] for r in esc})
        prior_at_test = {p: [r.get("site_total_escape") for r in esc if r["position"] == p][0] for p in test_pos}
        split_report[name] = {
            "rows": len(rows), "escape_rows": len(esc),
            "escape_rows_with_nonzero_prior": nz,
            "test_positions_with_full_matrix_prior": len(test_pos),
            "prior_for_heldout_positions_sample": dict(list(prior_at_test.items())[:10]),
        }
    rep["splits"] = split_report

    # multiseed: priors identical across seeds by construction (precomputed in standardized table)
    md = Path(args.multiseed_dir)
    seed_files = sorted(md.rglob("*train*.tsv")) if md.exists() else []
    seed_maps = {}
    for p in seed_files:
        rows = read_tsv(p)
        esc = [r for r in rows if r.get("assay_name") == "LY_CoV1404_escape"]
        seed_maps[p.parent.name] = {r["position"]: r.get("site_total_escape") for r in esc}
    # consistency: priors for the same position must be identical across seeds (they are global)
    mismatches = 0
    positions = sorted({pos for m in seed_maps.values() for pos in m})
    for pos in positions:
        vals = {str(seed_maps[s].get(pos)) for s in seed_maps if pos in seed_maps[s]}
        if len(vals) > 1:
            mismatches += 1
    rep["multiseed"] = {
        "n_seed_files": len(seed_files),
        "n_positions_seen": len(positions),
        "positions_with_cross_seed_prior_mismatch": mismatches,
        "priors_recomputed_per_seed": False,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != "splits"}, indent=1, ensure_ascii=False)[:2000])
    print("splits:", {k: {kk: vv for kk, vv in v.items() if kk != "prior_for_heldout_positions_sample"}
                        for k, v in rep["splits"].items()})
    print("written:", args.out)

if __name__ == "__main__":
    main()
