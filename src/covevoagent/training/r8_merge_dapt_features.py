#!/usr/bin/env python
"""R8 — overwrite dapt_pllr (+delta) in a dms_v3-style TSV with a fresh
score_dms_pllr output (same row order). Runs on ACP after the 2021-06 DAPT
retrains; keeps every other column untouched (incl. raw_esm_pllr, unchanged)."""
import csv
import sys

def main():
    dms_file, pllr_file, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
    n = 0
    with open(dms_file) as fd, open(pllr_file) as fp, open(out_file, "w", newline="") as fo:
        rd = csv.DictReader(fd, delimiter="\t")
        rp = csv.DictReader(fp, delimiter="\t")
        w = csv.DictWriter(fo, fieldnames=rd.fieldnames, delimiter="\t")
        w.writeheader()
        for r, p in zip(rd, rp):
            assert r["mutation"] == p["mutation"] and r["position"] == p["position"], \
                f"row misalignment at {r.get('variant_id')}: {r['mutation']} vs {p['mutation']}"
            dapt = float(p["pllr"])
            r["dapt_pllr"] = f"{dapt:.6f}"
            r["delta_pllr_dapt_minus_raw"] = f"{dapt - float(r['raw_esm_pllr']):.6f}"
            w.writerow(r)
            n += 1
    print(f"merged {n} rows -> {out_file}")

if __name__ == "__main__":
    main()
