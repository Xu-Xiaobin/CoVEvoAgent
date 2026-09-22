#!/usr/bin/env python
"""G16 helper — slice a "new batch" from the existing GISAID export (no new data).

The on-disk protein export (spikeprot0723.fasta, 17.4M records) actually covers
collection dates through 2025-07 — the full 2024-2025 test era. This script
streams it once, keeps records whose header date falls in [start, end], and
joins the 17.5M-row clean metadata by EPI id to produce the two inputs of
g16_surveillance_loop.py ingest (batch FASTA + GISAID-style metadata TSV).

Usage (ACP, one-shot, ~10-20 min CPU):
  python scripts/g16_make_batch_slice.py --start 2025-06 --end 2025-07 \
      --outdir output/surveillance_loop/batch_202506_07
"""
import argparse
import csv
import sys
from pathlib import Path
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
from covevoagent.data_prep.build_spike_datasets import stream_fasta  # noqa: E402

BIG_FASTA = (str(paths.data_dir()) + '/spikeprot0723/spikeprot0723.fasta')
META = (str(paths.cache_dir() / "data_processing") + '/tables/01_clean_metadata.tsv')


def header_date(header: str) -> str:
    parts = [p.strip() for p in header.replace(">", " ").split("|")]
    for p in parts:
        if len(p) >= 10 and p[4] == "-" and p[7] == "-" and p[:4].isdigit():
            return p[:10]
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM (inclusive)")
    ap.add_argument("--end", required=True, help="YYYY-MM (inclusive)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--fasta", default=BIG_FASTA, help="override the big FASTA (smoke)")
    ap.add_argument("--metadata", default=META, help="override the metadata table (smoke)")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ids, n_in, n_kept = set(), 0, 0
    batch_fa = outdir / "batch.fasta"
    with open(batch_fa, "w") as fh:
        for header, seq in stream_fasta(args.fasta):
            n_in += 1
            d = header_date(header)
            if not (args.start <= d[:7] <= args.end):
                continue
            sid = next((t.strip() for t in header.replace(">", " ").split("|")
                        if t.strip().startswith("EPI_ISL_")), "")
            if not sid:
                continue
            fh.write(f">{header}\n{seq}\n")
            ids.add(sid)
            n_kept += 1
            if n_in % 2_000_000 == 0:
                print(f"streamed {n_in} records, kept {n_kept}", flush=True)

    print(f"fasta slice: {n_kept} records (of {n_in} streamed)", flush=True)
    meta_out = outdir / "batch_metadata.tsv"
    n_meta = 0
    with open(args.metadata, encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        with open(meta_out, "w", newline="") as wf:
            w = csv.writer(wf, delimiter="\t")
            w.writerow(["Accession ID", "Lineage", "Host",
                        "Sample Collection Date", "Location"])
            for r in rd:
                sid = r.get("epi_isl_id") or r.get("Accession ID") or ""
                if sid not in ids:
                    continue
                w.writerow([sid, r.get("lineage", ""), r.get("host", ""),
                            r.get("sample_collection_date", ""), r.get("country", "")])
                n_meta += 1
    print(f"metadata join: {n_meta} rows -> {meta_out}")
    print(f"next: bash bash/g16_surveillance_acp.sh {batch_fa} {meta_out} {outdir.name}")


if __name__ == "__main__":
    main()
