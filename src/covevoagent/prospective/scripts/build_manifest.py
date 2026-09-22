#!/usr/bin/env python
"""Prospective leg step 3 — reference-coordinate RBD manifest for G16 scoring.

G16's built-in protein extractor (absolute 319-541 slicing + motif check) drops
modern Spikes because NTD indels shift the coordinates (7,343/7,584
"mapping_incomplete" in the first attempt — a genuine finding for the G16 line).
This builder instead slices the RBD out of Nextclade's ALIGNED S translation,
where coordinates are already reference-anchored, and emits G16's manifest schema.
"""
import csv
import json
from collections import Counter
from pathlib import Path
from covevoagent import paths

DATA = Path((str(paths.output_dir() / "prospective") + '/data'))
OUT = Path((str(paths.output_dir() / "prospective") + '/g16'))
RBD_START, RBD_END = 319, 541
MAX_X = 0.10
MIN_RBD = 200
# Same guard as the full-export builder: the PLLR/v3 heads have no embedding for a
# stop codon, so a stop-gain (e.g. L387*) is skipped rather than emitted. Strict no-op
# on this batch (0 stop-gains); verified by re-running and diffing the manifest.
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def read_fa(path):
    name, buf = None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    yield name, "".join(buf)
                name, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
    if name:
        yield name, "".join(buf)


def main():
    ref = ""
    for line in open((str(paths.output_dir()) + '/surveillance_loop/reference_spike.fasta')):
        if not line.startswith(">"):
            ref += line.strip()
    ref_rbd = ref[RBD_START - 1:RBD_END]
    meta = {r["strain"]: r for r in
            csv.DictReader(open(DATA / "gisaid_metadata.tsv"), delimiter="\t") if r.get("strain")}
    OUT.mkdir(parents=True, exist_ok=True)
    kept, dropped = Counter(), Counter()
    with open(OUT / "batch_manifest.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["sequence_id", "collection_date", "lineage", "country", "host",
                    "extraction_method", "mapping_complete", "failure_reason",
                    "n_substitutions", "n_deletions", "n_ambiguous", "rbd_sequence", "mutations"])
        for name, aln in read_fa(DATA / "nextclade_out" / "nextclade.cds_translation.S.fasta"):
            m = meta.get(name, {})
            epi, date = m.get("gisaid_epi_isl", ""), m.get("date", "")
            if not epi or not date:
                dropped["missing_meta"] += 1
                continue
            if len(aln) < RBD_END:
                dropped["aln_too_short"] += 1
                continue
            rbd_aln = aln[RBD_START - 1:RBD_END]
            n_del = rbd_aln.count("-")
            rbd = rbd_aln.replace("-", "")
            if len(rbd) < MIN_RBD:
                dropped["rbd_too_short"] += 1
                continue
            if rbd.count("X") / len(rbd) > MAX_X:
                dropped["rbd_high_x"] += 1
                continue
            n_x = rbd.count("X")
            subs = []
            for i, aa in enumerate(rbd[:len(ref_rbd)]):
                r = ref_rbd[i]
                if aa != r and aa != "X" and aa in STD_AA:
                    subs.append(f"{r}{RBD_START + i}{aa}")
            w.writerow([epi, date, m.get("pangolin_lineage", ""), m.get("location", ""),
                        m.get("host", ""), "nextclade_aligned", "true", "",
                        len(subs), n_del, n_x, rbd, ";".join(subs)])
            kept["kept"] += 1
    rep = {"kept": kept["kept"], "dropped": dict(dropped),
           "manifest": str(OUT / "batch_manifest.tsv")}
    (OUT / "ingest_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
