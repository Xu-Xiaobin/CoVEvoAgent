#!/usr/bin/env python
"""Prospective leg step 1 — GISAID whole-genome FASTA → Spike protein FASTA.

The Augur-pipeline package ships nucleotide genomes only, and Spike CDS offsets
vary across submissions (observed 21,475 / 21,481 / 21,510 vs the 21,563
reference), so coordinates are anchored by motif rather than hardcoded.

QC: CDS must translate with an M start, no internal stop, length 1,260-1,280 aa,
CDS N-fraction ≤ 1%. Output is G16-ingestable (``>Spike|virus|date|EPI_ISL_...``).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from Bio.Seq import Seq
from covevoagent import paths

DATA = Path((str(paths.output_dir() / "prospective") + '/data'))
REF = Path((str(paths.output_dir()) + '/surveillance_loop/reference_spike.fasta'))
OUT_FA = DATA / "spike_batch.fasta"
OUT_META = DATA / "metadata_g16.tsv"
OUT_REPORT = DATA / "translate_report.json"

CDS_LEN = 3822
ANCHOR = "ATGTTTGTTTTTCTTGTTTTATTGCCACTAGTCTCTAGTCAGTGTGTTAATCTTACAACCAGAACTCAATTACCCCCTGCATATACTAATTCTTTCACACGTGGTGTTTATTACCCTGACAAAG"  # first 120 nt of the Wuhan Spike CDS


def first_sequence(path, is_fasta=True):
    seqs = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if is_fasta and line.startswith(">"):
                if seqs:
                    break
                continue
            seqs.append(line.strip())
    return "".join(seqs)


def find_cds(genome):
    """Return (offset, strand) of the Spike CDS start, or (None, None)."""
    for strand, seq in (("+", genome), ("-", str(Seq(genome).reverse_complement()))):
        idx = seq.find(ANCHOR)
        if idx >= 0:
            return idx, strand
        # tolerate up to 3 mismatches in the first 60 nt
        probe = ANCHOR[:60]
        for i in range(0, max(0, len(seq) - 60)):
            if sum(1 for a, b in zip(seq[i:i + 60], probe) if a != b) <= 3:
                return i, strand
    return None, None


def main():
    ref = first_sequence(REF, is_fasta=True)
    ref_cds = ref  # reference spike protein (1,273 aa)
    meta_rows = list(csv.DictReader(open(DATA / "gisaid_metadata.tsv", encoding="utf-8", errors="replace"), delimiter="\t"))
    kept, dropped = Counter(), Counter()
    # Augur-package genome headers carry the strain name only; resolve the
    # accession through the metadata's strain column.
    meta = {r.get("gisaid_epi_isl", ""): r for r in meta_rows}
    strain2epi = {(r.get("strain") or "").strip(): r.get("gisaid_epi_isl", "")
                  for r in meta_rows if r.get("strain")}
    with open(OUT_FA, "w") as fa, open(OUT_META, "w", newline="") as mf:
        w = csv.writer(mf, delimiter="\t")
        w.writerow(["Virus name", "Accession ID", "Collection date", "Location", "Host", "Lineage"])
        name, buf = None, []
        for line in open(DATA / "gisaid_genomes.fasta", encoding="utf-8", errors="replace"):
            if line.startswith(">"):
                if name:
                    _emit(name, "".join(buf), meta, strain2epi, fa, w, kept, dropped, ref_cds)
                name, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
        if name:
            _emit(name, "".join(buf), meta, strain2epi, fa, w, kept, dropped, ref_cds)
    report = {"n_input": sum(kept.values()) + sum(dropped.values()), "kept": dict(kept),
              "dropped": dict(dropped), "fasta": str(OUT_FA), "metadata": str(OUT_META)}
    OUT_REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def _emit(header, genome, meta, strain2epi, fa, meta_writer, kept, dropped, ref_cds):
    # header: hCoV-19/.../2026|EPI_ISL_xxx|<date>  OR strain only
    parts = header.split("|")
    epi = next((p.strip() for p in parts if p.strip().startswith("EPI_ISL_")), "")
    strain_key = parts[0].strip()
    if not epi:
        epi = strain2epi.get(strain_key, "")
    if not epi:
        dropped["no_accession"] += 1
        return
    if len(genome) < 1000:
        dropped["too_short"] += 1
        return
    off, strand = find_cds(genome)
    if off is None:
        dropped["cds_not_found"] += 1
        return
    seq = genome if strand == "+" else str(Seq(genome).reverse_complement())
    cds = seq[off:off + CDS_LEN]
    if len(cds) < CDS_LEN:
        dropped["cds_truncated"] += 1
        return
    if cds.count("N") / CDS_LEN > 0.01:
        dropped["cds_high_n"] += 1
        return
    prot = str(Seq(cds).translate())
    if not prot.startswith("M"):
        dropped["no_start"] += 1
        return
    internal = prot[:-1].count("*")
    if internal:
        dropped["internal_stop"] += 1
        return
    prot = prot.rstrip("*")
    if not (1260 <= len(prot) <= 1280):
        dropped["length_out_of_range"] += 1
        return
    m = meta.get(epi, {})
    strain = m.get("strain") or m.get("virus") or header.split("|")[0]
    date = m.get("date", "")
    loc = m.get("location", "")
    host = m.get("host", "")
    lin = m.get("pangolin_lineage", "")
    fa.write(f">Spike|{strain}|{date}|{epi}\n")
    for i in range(0, len(prot), 60):
        fa.write(prot[i:i + 60] + "\n")
    meta_writer.writerow([strain, epi, date, loc, host, lin])
    kept["kept"] += 1


if __name__ == "__main__":
    main()
