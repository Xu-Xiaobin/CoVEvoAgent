#!/usr/bin/env python
"""Prospective leg step 2 — Nextclade S translations → G16-ingestable batch.

Keeps sequences with an essentially complete Spike (degapped length ≥ 1,250,
no internal stop, X fraction ≤ 0.02) and writes:
  spikeprot_batch.fasta  (>Spike|strain|date|EPI_ISL_...)
  metadata_g16.tsv       (Virus name / Accession ID / Collection date / Location / Host / Lineage)
"""
import csv
import json
from collections import Counter
from pathlib import Path
from covevoagent import paths

DATA = Path((str(paths.output_dir() / "prospective") + '/data'))
NC = DATA / "nextclade_out"
MIN_LEN = 1250
MAX_X = 0.02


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
    meta = {r["strain"]: r for r in
            csv.DictReader(open(DATA / "gisaid_metadata.tsv"), delimiter="\t") if r.get("strain")}
    kept, dropped = Counter(), Counter()
    with open(DATA / "spikeprot_batch.fasta", "w") as fa, \
         open(DATA / "metadata_g16.tsv", "w", newline="") as mf:
        w = csv.writer(mf, delimiter="\t")
        w.writerow(["Virus name", "Accession ID", "Collection date", "Location", "Host", "Lineage"])
        for name, aln in read_fa(NC / "nextclade.cds_translation.S.fasta"):
            prot = aln.replace("-", "")
            if len(prot) < MIN_LEN:
                dropped["too_short"] += 1
                continue
            if "*" in prot.rstrip("*"):
                dropped["internal_stop"] += 1
                continue
            if prot.count("X") / len(prot) > MAX_X:
                dropped["high_x"] += 1
                continue
            prot = prot.rstrip("*").replace("*", "X")
            m = meta.get(name, {})
            epi = m.get("gisaid_epi_isl", "")
            date = m.get("date", "")
            if not epi or not date:
                dropped["missing_meta"] += 1
                continue
            fa.write(f">Spike|{name}|{date}|{epi}\n")
            for i in range(0, len(prot), 60):
                fa.write(prot[i:i + 60] + "\n")
            w.writerow([name, epi, date, m.get("location", ""), m.get("host", ""),
                        m.get("pangolin_lineage", "")])
            kept["kept"] += 1
    rep = {"kept": kept["kept"], "dropped": dict(dropped)}
    (DATA / "build_batch_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
