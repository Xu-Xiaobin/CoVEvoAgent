#!/usr/bin/env python
"""Full-export leg step 1 — merge the 45 GISAID FASTA chunks, dedupe by EPI_ISL,
and build a metadata table straight from the FASTA headers.

Why this exists: the two uploads are "Nucleotide Sequences (FASTA)" exports, not
Augur packages, so there is NO metadata.tsv. Everything the prospective leg needs
is in the header:  >hCoV-19/<Country>/<Strain>|<EPI_ISL>|<YYYY-MM-DD>
Columns that are genuinely absent (host, date_submitted, age/sex/lab) cannot be
recovered from FASTA — see README "What this export cannot do".
Lineage/clade are filled in later from Nextclade, not from metadata.
"""
import argparse, glob, json, os, re
from collections import Counter
from covevoagent import paths

HDR = re.compile(r"^>(\S+)\|(EPI_ISL_\d+)\|(\d{4})-(\d{1,2})-(\d{1,2})$")


def norm_date(y, m, d):
    return "%04d-%02d-%02d" % (int(y), int(m), int(d))


def read_fa(path):
    name, buf = None, []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    yield name, buf
                name, buf = line.strip(), []
            else:
                buf.append(line.strip())
    if name:
        yield name, buf


def chunk_key(p):
    b = os.path.basename(p)
    return b[len("gisaid_fasta_"):-len(".fasta")].split("_to_")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(paths.data_dir() / "gisaid_full"))
    ap.add_argument("--out-dir", default=(str(paths.output_dir() / "prospective/full_export") + '/data'))
    ap.add_argument("--min-date", default=None, help="keep only collection_date >= this (ISO)")
    ap.add_argument("--fasta-name", default=None)
    ap.add_argument("--no-fasta", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    fname = a.fasta_name or ("window_ge%s.fasta" % a.min_date.replace("-", "")
                             if a.min_date else "all_records.fasta")
    fpath = os.path.join(a.out_dir, fname)

    chunks = sorted(glob.glob(os.path.join(a.root, "*", "gisaid_fasta_*.fasta")), key=chunk_key)
    seen, dups = set(), Counter()
    months, bad_hdr = Counter(), []
    n_in = n_out = n_dup = n_pre = n_bad = 0
    bases = 0
    fh = None if a.no_fasta else open(fpath, "w")
    mh = open(os.path.join(a.out_dir, "metadata_from_headers.tsv"), "w")
    mh.write("strain\tgisaid_epi_isl\tdate\tcountry\tsource_file\n")
    for path in chunks:
        base = os.path.basename(path)
        for hdr, buf in read_fa(path):
            n_in += 1
            m = HDR.match(hdr)
            if not m:
                n_bad += 1
                bad_hdr.append(hdr[:80])
                continue
            strain, epi = m.group(1), m.group(2)
            date = norm_date(m.group(3), m.group(4), m.group(5))
            if epi in seen:
                n_dup += 1
                dups[epi] += 1
                continue
            seen.add(epi)
            if a.min_date and date < a.min_date:
                n_pre += 1
                continue
            if fh:
                fh.write(">%s|%s|%s\n" % (epi, strain, date))
                fh.write("\n".join(buf) + "\n")
            country = strain.split("/")[1] if strain.count("/") >= 2 else ""
            mh.write("%s\t%s\t%s\t%s\t%s\n" % (strain, epi, date, country, base))
            months[date[:7]] += 1
            bases += sum(len(x) for x in buf)
            n_out += 1
    if fh:
        fh.close()
    mh.close()
    rep = {"chunks": len(chunks), "records_seen": n_in, "records_kept": n_out,
           "duplicates_dropped": n_dup, "before_min_date": n_pre, "bad_headers": n_bad,
           "bad_header_examples": bad_hdr[:5], "min_date_filter": a.min_date,
           "fasta": None if a.no_fasta else fpath, "bases_kept": bases,
           "metadata": os.path.join(a.out_dir, "metadata_from_headers.tsv"),
           "monthly_kept": dict(sorted(months.items()))}
    json.dump(rep, open(os.path.join(a.out_dir, "merge_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "monthly_kept"}, indent=1))
    print("monthly_kept:", dict(sorted(months.items())))


if __name__ == "__main__":
    main()
