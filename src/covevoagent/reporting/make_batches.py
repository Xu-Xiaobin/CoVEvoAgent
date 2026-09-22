#!/usr/bin/env python
"""Build four surveillance batches from the on-disk GISAID export in ONE pass.

The stock helper (scripts/g16_make_batch_slice.py) streams the 24 GB protein
export once per window. Here we stream it once for all four windows and build
the GISAID-style metadata TSV straight from the FASTA headers, which avoids the
17.5M-row metadata join entirely (date, host and accession are all in the header).

Usage:
  python make_batches.py --cap 1500 [--outdir <dir>]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from covevoagent.data_prep.build_spike_datasets import stream_fasta  # noqa: E402
from covevoagent import paths

BIG_FASTA = (str(paths.data_dir()) + '/spikeprot0723/spikeprot0723.fasta')
DEFAULT_OUT = Path((str(paths.output_dir()) + '/surveillance_loop/agent_batches'))

# three-month windows after each rolling origin used elsewhere in the project
WINDOWS = {
    "w2021H2a": ("2021-07", "2021-09"),
    "w2022H1a": ("2022-01", "2022-03"),
    "w2022H2a": ("2022-07", "2022-09"),
    "w2023H1a": ("2023-01", "2023-03"),
}
META_HEADER = ["Accession ID", "Sample Collection Date", "Host", "Lineage", "Location", "Virus Strain Name"]


def parse_header(header: str) -> dict:
    parts = [p.strip() for p in header.replace(">", " ").split("|")]
    date = next((p for p in parts if len(p) >= 10 and p[4] == "-" and p[7] == "-"), "")
    acc = next((p for p in parts if p.startswith("EPI_ISL_")), "")
    strain = parts[1] if len(parts) > 1 else ""
    host = parts[6] if len(parts) > 6 else ""
    location = parts[5] if len(parts) > 5 else ""
    return {"date": date[:10], "accession": acc, "strain": strain, "host": host, "location": location}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=1500, help="max sequences per window")
    ap.add_argument("--fasta", default=BIG_FASTA)
    ap.add_argument("--outdir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)
    prefixes = {}
    for name, (start, end) in WINDOWS.items():
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        prefixes[name] = {"start": start, "end": end, "dir": d, "n": 0,
                          "fa": open(d / "batch.fasta", "w"),
                          "me": open(d / "batch_metadata.tsv", "w", newline="")}
        csv.writer(prefixes[name]["me"], delimiter="\t").writerow(META_HEADER)

    t0 = time.time()
    n_seen = 0
    for header, seq in stream_fasta(args.fasta):
        n_seen += 1
        if n_seen % 2000000 == 0:
            done = sum(w["n"] for w in prefixes.values())
            print(f"  scanned {n_seen/1e6:.1f}M records, kept {done}, "
                  f"{time.time()-t0:.0f}s", flush=True)
        info = parse_header(header)
        month = info["date"][:7]
        if not month:
            continue
        for win in prefixes.values():
            if win["n"] >= args.cap:
                continue
            if win["start"] <= month <= win["end"]:
                win["fa"].write(f">{header}\n{seq}\n")  # stream_fasta strips the ">"
                csv.writer(win["me"], delimiter="\t").writerow(
                    [info["accession"], info["date"], info["host"], "", info["location"], info["strain"]])
                win["n"] += 1
                break
        if all(w["n"] >= args.cap for w in prefixes.values()):
            print(f"  all windows full after {n_seen} records", flush=True)
            break

    for name, win in prefixes.items():
        win["fa"].close()
        win["me"].close()
        print(f"{name}: {win['n']} sequences -> {win['dir']}")
    print(f"done in {time.time()-t0:.0f}s, scanned {n_seen} records")


if __name__ == "__main__":
    main()
