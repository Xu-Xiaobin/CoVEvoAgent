#!/usr/bin/env python
"""G36 correction step 1 - rebuild substitution lists with an explicit column -> position mapping.

The full-export builder stripped alignment gaps BEFORE indexing positions, so for the 90.8% of rows
carrying the era's dominant V483- deletion every label at position >= 484 is shifted by one (see
CORRECTION.md). This script re-derives every sequence's substitutions directly from the Nextclade S
alignment, walking the window columns against a reference-position table, so a gap never collapses
the coordinate system. Deletions are recorded explicitly.

Output: tokens_corrected.tsv (sequence_id, collection_date, n_subs, tokens, n_del, del_positions),
        corrected_facts.json
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path
from covevoagent import paths

HERE = paths.output_dir() / "prospective/corrected_run"
ALN = paths.output_dir() / "prospective/prospective_leg/full_export/data/nextclade_out/nextclade.cds_translation.S.fasta"
MANIFEST = paths.output_dir() / "prospective/prospective_leg/full_export/g16/batch_manifest.tsv"
WIN_START_COL = 318            # 0-based; alignment column 318 == spike residue 319
WIN_END_COL = 541              # exclusive; column 540 == residue 541
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def wuhan_rbd() -> str:
    for line in open(paths.data_dir() / "prepared/full_seqid_aligned/rbd_train.drop56.tsv"):
        if line.startswith("EPI_ISL_402124"):
            return line.split("\t")[1].strip()
    raise SystemExit("reference not found")


def main() -> int:
    ref = wuhan_rbd()
    pos_of_col = {c: 319 + (c - WIN_START_COL) for c in range(WIN_START_COL, WIN_END_COL)}
    ref_at = {pos_of_col[c]: ref[c - WIN_START_COL] for c in pos_of_col}

    wanted = {}
    for path in (MANIFEST, paths.output_dir() / "prospective/prospective_leg/full_export/g16/batch_manifest.tsv"):
        for line in open(path):
            f = line.split("\t")
            if f[0] == "sequence_id":
                continue
            wanted.setdefault(f[0], f[1])
    print(f"union manifest ids: {len(wanted):,} | reference RBD {len(ref)} aa")

    out_rows, stats = [], Counter()
    name = None
    with open(ALN) as fh:
        for line in fh:
            if line.startswith(">"):
                name = line[1:].strip().split("|")[0]
            elif name is not None:
                aln = line.strip()
                if name in wanted:
                    win = aln[WIN_START_COL:WIN_END_COL]
                    toks, dels = [], []
                    for j, aa in enumerate(win):
                        pos = 319 + j
                        if aa == "-":
                            dels.append(pos)
                            continue
                        if aa == "X" or aa not in STD_AA:
                            stats["nonstandard"] += 1
                            continue
                        if aa != ref_at[pos]:
                            toks.append(f"{ref_at[pos]}{pos}{aa}")
                    out_rows.append((name, wanted[name], len(toks), ";".join(toks),
                                     len(dels), ";".join(str(d) for d in dels)))
                    stats["kept"] += 1
                name = None
    print(f"rows rebuilt: {stats['kept']:,} | nonstandard residues skipped: {stats['nonstandard']}")

    with open(HERE / "tokens_corrected_union.tsv", "w") as fh:
        fh.write("sequence_id\tcollection_date\tn_subs\ttokens\tn_del\tdel_positions\n")
        for r in out_rows:
            fh.write("\t".join(str(x) for x in r) + "\n")

    alltok = Counter()
    for r in out_rows:
        if r[3]:
            alltok.update(r[3].split(";"))
    delpos = Counter()
    for r in out_rows:
        if r[5]:
            delpos.update(r[5].split(";"))
    facts = {"reference_rbd_len": len(ref), "rows": len(out_rows),
             "distinct_tokens": len(alltok), "top_tokens": alltok.most_common(30),
             "most_common_deletions": delpos.most_common(8),
             "rows_with_del483": sum(1 for r in out_rows if "483" in (r[5] or "").split(";")),
             "note": "positions are reference coordinates; deletions are recorded, never collapsed"}
    (HERE / "corrected_facts_union.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(json.dumps({k: v for k, v in facts.items() if k != "top_tokens"}, indent=1))
    print("top tokens:", facts["top_tokens"][:18])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
