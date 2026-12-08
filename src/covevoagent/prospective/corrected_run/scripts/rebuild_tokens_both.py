#!/usr/bin/env python
"""Corrected token rebuild for BOTH window corpora, each from its own Nextclade S alignment.

The first-pass leg has its own alignment (`agent/prospective_leg/data/nextclade_out/`), which covers
the pre-window rows (2024-09 → 2025-07-09) that the full-export alignment does not contain. Rebuilding
both is what makes the corrected re-runs comparable with the published ones: G28's pre-window baseline
and G30's full window both live on sequences outside the 2025-07-10 window.

Rule identical to fix_del483/rebuild_tokens.py: walk the 223 alignment columns against an explicit
column -> reference-position table, so a gap never collapses the coordinate system.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
LEG = paths.output_dir() / "prospective/prospective_leg"
HERE = Path(__file__).resolve().parent.parent
WIN_START_COL, WIN_END_COL = 318, 541
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")

SOURCES = [
    ("full_export", LEG / "full_export/data/nextclade_out/nextclade.cds_translation.S.fasta",
     LEG / "full_export/g16/batch_manifest.tsv", HERE / "tokens_corrected_full.tsv"),
    ("first_pass", LEG / "data/nextclade_out/nextclade.cds_translation.S.fasta",
     LEG / "g16/batch_manifest.tsv", HERE / "tokens_corrected_firstpass.tsv"),
]


def strain_bridge() -> dict:
    """strain name -> EPI_ISL, from the first-pass batch metadata (the alignment is keyed by strain)."""
    out = {}
    p = LEG / "data/metadata_g16.tsv"
    if p.exists():
        with open(p) as fh:
            head = fh.readline().rstrip("\n").split("\t")
            i_s = head.index("Virus name") if "Virus name" in head else 0
            i_a = head.index("Accession ID") if "Accession ID" in head else 1
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) > max(i_s, i_a):
                    out[f[i_s]] = f[i_a]
    return out


def wuhan_rbd() -> str:
    for line in open(paths.data_dir() / "prepared/full_seqid_aligned/rbd_train.drop56.tsv"):
        if line.startswith("EPI_ISL_402124"):
            return line.split("\t")[1].strip()
    raise SystemExit("reference not found")


def main() -> int:
    ref = wuhan_rbd()
    ref_at = {319 + (c - WIN_START_COL): ref[c - WIN_START_COL] for c in range(WIN_START_COL, WIN_END_COL)}
    summary = {}
    for name, aln_path, manifest, out_path in SOURCES:
        wanted = {}
        with open(manifest) as fh:
            head = fh.readline().rstrip("\n").split("\t")
            i_id, i_date = head.index("sequence_id"), head.index("collection_date")
            i_strain = head.index("virus_strain_name") if "virus_strain_name" in head else None
            for line in fh:
                f = line.rstrip("\n").split("\t")
                wanted[f[i_id]] = f[i_date]
                if i_strain is not None:
                    wanted.setdefault(f[i_strain], f[i_date])   # first-pass headers carry the strain
        rows, stats = [], Counter()
        seen = set()
        bridge = strain_bridge() if name == "first_pass" else {}
        with open(aln_path) as fh:
            key = None
            for line in fh:
                if line.startswith(">"):
                    # header conventions differ: the full export was merged as
                    # `>EPI_ISL_x|strain|date`, the first-pass batch kept GISAID's own
                    # `>hCoV-19/<strain>/<year>` — take the first field that looks like an accession
                    parts = line[1:].strip().split("|")
                    key = next((x for x in parts if x.startswith("EPI_ISL_")), parts[0])
                elif key is not None:
                    key = bridge.get(key, key) if bridge else key
                    if key in wanted and key not in seen:
                        seen.add(key)
                        win = line.strip()[WIN_START_COL:WIN_END_COL]
                        toks, dels = [], []
                        for j, aa in enumerate(win):
                            pos = 319 + j
                            if aa == "-":
                                dels.append(pos); continue
                            if aa == "X" or aa not in STD_AA:
                                stats["nonstandard"] += 1; continue
                            if aa != ref_at[pos]:
                                toks.append(f"{ref_at[pos]}{pos}{aa}")
                        rows.append((key, wanted[key], len(toks), ";".join(toks), len(dels),
                                     ";".join(str(d) for d in dels)))
                    key = None
        with open(out_path, "w") as fh:
            fh.write("sequence_id\tcollection_date\tn_subs\ttokens\tn_del\tdel_positions\n")
            for r in rows:
                fh.write("\t".join(str(x) for x in r) + "\n")
        alltok = Counter()
        for r in rows:
            alltok.update([t for t in r[3].split(";") if t])
        summary[name] = {"alignment": str(aln_path.relative_to(REPO)), "manifest": str(manifest.relative_to(REPO)),
                         "rows_written": len(rows), "manifest_rows": len(wanted),
                         "distinct_tokens": len(alltok), "top_tokens": alltok.most_common(12),
                         "rows_missing_from_alignment": len(set(wanted) - seen)}
        print(f"{name}: {len(rows)} rows written of {len(wanted)} manifest rows | "
              f"{len(alltok)} distinct tokens | missing from alignment: {len(set(wanted) - seen)}")
    (HERE / "tokens_both_facts.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
