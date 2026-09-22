#!/usr/bin/env python
"""Full-export leg step 3 — reference-coordinate RBD manifest for G16 scoring.

Same method as the first-pass builder (slice the RBD out of Nextclade's ALIGNED
S translation, where coordinates are reference-anchored, because G16's built-in
extractor drops modern Spikes on NTD indels), but parameterised so it can run on
either metadata flavour:
  * Augur-package metadata (first pass): looked up by `strain`
  * header-derived metadata (full export): looked up by `gisaid_epi_isl`, which is
    the first field of the merged FASTA header `>EPI_ISL_x|strain|date`
Optional Nextclade TSV supplies lineage/clade and the QC verdict.
"""
import argparse, csv, json, os
from collections import Counter
from pathlib import Path
from covevoagent import paths

RBD_START, RBD_END = 319, 541
MAX_X = 0.10
MIN_RBD = 200
# The substitution endpoint is defined over the 20 standard residues: the PLLR head
# and the v3 heads have no embedding for a stop codon, so a stop-gain (e.g. L387*)
# is a truncation, not a substitution, and cannot be scored by either. Emitting one
# crashes `score` inside `pllr_batch` (aa2id["*"] -> KeyError) *after* Nextclade has
# already burned its 30 minutes -- found the hard way on 2026-09-14, 3 records of
# 131,381. They are skipped here and counted in the ingest report, never silently.
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")
REF = (str(paths.output_dir()) + '/surveillance_loop/reference_spike.fasta')


def read_fa(path):
    name, buf = None, []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    yield name, "".join(buf)
                name, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
    if name:
        yield name, "".join(buf)


def load_meta(path):
    by_strain, by_epi = {}, {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            st = r.get("strain", "")
            ep = r.get("gisaid_epi_isl", "")
            if st:
                by_strain[st] = r
            if ep:
                by_epi[ep] = r
    return by_strain, by_epi


def load_tsv(path, cols=("seqName", "clade", "Nextclade_pango", "qc.overallStatus")):
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[r.get("seqName", "")] = {c: r.get(c, "") for c in cols}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nextclade-s", required=True)
    ap.add_argument("--nextclade-tsv", default=None)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ref = "".join(l.strip() for l in open(REF) if not l.startswith(">"))
    ref_rbd = ref[RBD_START - 1:RBD_END]
    by_strain, by_epi = load_meta(args.metadata)
    nc = load_tsv(args.nextclade_tsv)
    kept, dropped = Counter(), Counter()
    qcstat, lineage = Counter(), Counter()
    nonstd_examples = Counter()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["sequence_id", "collection_date", "lineage", "clade", "country",
                    "host", "extraction_method", "mapping_complete", "failure_reason",
                    "n_substitutions", "n_deletions", "n_ambiguous", "qc_status",
                    "rbd_sequence", "mutations"])
        for name, aln in read_fa(args.nextclade_s):
            parts = name.split("|")
            m = (by_epi.get(parts[0]) if len(parts) > 1 else None) or by_strain.get(name) or {}
            epi = m.get("gisaid_epi_isl", "") or (parts[0] if len(parts) > 1 else "")
            date = m.get("date", "") or (parts[2] if len(parts) > 2 else "")
            if not epi or not date:
                dropped["missing_meta"] += 1
                continue
            info = nc.get(name, {})
            qcstat[info.get("qc.overallStatus", "unknown")] += 1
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
            subs = [f"{ref_rbd[i]}{RBD_START + i}{aa}"
                    for i, aa in enumerate(rbd[:len(ref_rbd)])
                    if aa != ref_rbd[i] and aa != "X" and aa in STD_AA]
            skipped = [f"{ref_rbd[i]}{RBD_START + i}{aa}"
                       for i, aa in enumerate(rbd[:len(ref_rbd)])
                       if aa != ref_rbd[i] and aa != "X" and aa not in STD_AA]
            if skipped:
                dropped["nonstandard_substitution"] += 1
                nonstd_examples.update(skipped)
            lin = info.get("Nextclade_pango", "") or m.get("pangolin_lineage", "")
            lineage[lin.split(".")[0]] += 1
            w.writerow([epi, date, lin, info.get("clade", "") or m.get("GISAID_clade", ""),
                        m.get("country", "") or m.get("location", ""), m.get("host", ""),
                        "nextclade_aligned", "true", "", len(subs), n_del, rbd.count("X"),
                        info.get("qc.overallStatus", ""), rbd, ";".join(subs)])
            kept["kept"] += 1
    rep = {"kept": kept["kept"], "dropped": dict(dropped), "manifest": args.out,
           "qc_status": dict(qcstat), "top_lineages": dict(lineage.most_common(10)),
           "nonstandard_substitutions_skipped": dict(nonstd_examples),
           "note": "dropped['nonstandard_substitution'] counts SEQUENCES carrying a residue "
                   "outside the 20 standard amino acids (stop-gain); those substitutions are "
                   "excluded from the mutations column and from n_substitutions."}
    json.dump(rep, open(os.path.join(os.path.dirname(args.out), "ingest_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
