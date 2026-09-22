#!/usr/bin/env python
"""Add row-aligned PLLR and mutation features to the existing DMS splits."""
import argparse
import csv
import math
from pathlib import Path

AA = {
    # charge, hydrophobicity (Kyte-Doolittle), volume, polarity
    "A": (0, 1.8, 88.6, 8.1), "R": (1, -4.5, 173.4, 10.5), "N": (0, -3.5, 114.1, 11.6),
    "D": (-1, -3.5, 111.1, 13.0), "C": (0, 2.5, 108.5, 5.5), "Q": (0, -3.5, 143.8, 10.5),
    "E": (-1, -3.5, 138.4, 12.3), "G": (0, -0.4, 60.1, 9.0), "H": (0.1, -3.2, 153.2, 10.4),
    "I": (0, 4.5, 166.7, 5.2), "L": (0, 3.8, 166.7, 4.9), "K": (1, -3.9, 168.6, 11.3),
    "M": (0, 1.9, 162.9, 5.7), "F": (0, 2.8, 189.9, 5.2), "P": (0, -1.6, 112.7, 8.0),
    "S": (0, -0.8, 89.0, 9.2), "T": (0, -0.7, 116.1, 8.6), "W": (0, -0.9, 227.8, 5.4),
    "Y": (0, -1.3, 193.6, 6.2), "V": (0, 4.2, 140.0, 5.9),
}


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dms_file", required=True)
    p.add_argument("--raw_pllr", required=True)
    p.add_argument("--dapt_pllr", required=True)
    p.add_argument("--output_file", required=True)
    args = p.parse_args()
    dms, raw, dapt = read(args.dms_file), read(args.raw_pllr), read(args.dapt_pllr)
    if not (len(dms) == len(raw) == len(dapt)):
        raise ValueError(f"Row count mismatch: DMS={len(dms)} raw={len(raw)} DAPT={len(dapt)}")
    fields = [
        "raw_esm_pllr", "dapt_pllr", "delta_pllr_dapt_minus_raw", "local_position_0based",
        "delta_charge", "delta_hydrophobicity", "delta_volume", "delta_polarity",
        "is_to_proline", "is_to_glycine", "is_to_cysteine", "is_rbm",
    ]
    for row, rr, dr in zip(dms, raw, dapt):
        if (row["mutation"], row["position"], row["assay_name"]) != (
            rr["mutation"], rr["position"], rr["assay_name"]
        ) or (row["mutation"], row["position"], row["assay_name"]) != (
            dr["mutation"], dr["position"], dr["assay_name"]
        ):
            raise ValueError(f"PLLR row alignment failed at {row.get('variant_id')}")
        rv, dv = float(rr["pllr"]), float(dr["pllr"])
        wt, mut = row["wt_aa"], row["mut_aa"]
        a, b = AA[wt], AA[mut]
        row.update({
            "raw_esm_pllr": rv, "dapt_pllr": dv, "delta_pllr_dapt_minus_raw": dv-rv,
            "local_position_0based": int(row["position"])-319,
            "delta_charge": b[0]-a[0], "delta_hydrophobicity": b[1]-a[1],
            "delta_volume": b[2]-a[2], "delta_polarity": b[3]-a[3],
            "is_to_proline": int(mut=="P"), "is_to_glycine": int(mut=="G"),
            "is_to_cysteine": int(mut=="C"), "is_rbm": int(438 <= int(row["position"]) <= 506),
        })
        key_escape = str(row.get("is_key_escape_site", "")).strip().lower()
        row["is_key_escape_site"] = int(key_escape in {"1", "true", "yes"})
        for key in ("site_total_escape", "site_max_escape"):
            if row.get(key, "") == "":
                row[key] = 0
    out = Path(args.output_file); out.parent.mkdir(parents=True, exist_ok=True)
    names = list(dms[0])
    names += [x for x in fields if x not in names]
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, names, delimiter="\t", extrasaction="ignore")
        w.writeheader(); w.writerows(dms)
    print(f"Wrote {len(dms)} rows: {out}")


if __name__ == "__main__":
    main()
