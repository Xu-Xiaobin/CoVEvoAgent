#!/usr/bin/env python
"""Rebuild both corrected manifests from the union token rebuild (keeps every manifest row that the
alignment covers, including the pre-window rows G28/G30 need)."""
from __future__ import annotations

import json
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
LEG = paths.output_dir() / "prospective/prospective_leg"
HERE = Path(__file__).resolve().parent.parent

JOBS = [
    (LEG / "g16/batch_manifest.tsv", HERE / "tokens_corrected_firstpass.tsv", HERE / "g16/batch_manifest.tsv"),
    (LEG / "full_export/g16/batch_manifest.tsv", HERE / "tokens_corrected_full.tsv",
     HERE / "full_export/g16/batch_manifest.tsv"),
]


def build(src: Path, tokens: Path, out_path: Path) -> dict:
    meta = {}
    with open(src) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(head)}
        i_id, i_date = idx["sequence_id"], idx["collection_date"]
        for line in fh:
            f = line.rstrip("\n").split("\t")
            meta[f[i_id]] = f
    rows, blank = 0, 0
    with open(tokens) as fh, open(out_path, "w") as out:
        th = fh.readline().rstrip("\n").split("\t")
        ti = {c: i for i, c in enumerate(th)}
        out.write("\t".join(head) + "\n")
        for line in fh:
            f = line.rstrip("\n").split("\t")
            base = meta.get(f[ti["sequence_id"]])
            if base is None:
                continue
            rec = list(base)
            toks = f[ti["tokens"]]
            rec[idx["mutations"]] = toks
            rec[idx["n_substitutions"]] = str(len([x for x in toks.split(";") if x]))
            rec[idx["n_deletions"]] = f[ti["n_del"]]
            out.write("\t".join(rec) + "\n")
            rows += 1
            blank += (toks == "")
    return {"source": str(src.relative_to(REPO)), "tokens": str(tokens.relative_to(REPO)),
            "out": str(out_path.relative_to(REPO)), "rows": rows, "manifest_rows": len(meta),
            "rows_dropped_not_in_alignment": len(meta) - rows, "rows_with_no_substitution": blank}


def main() -> int:
    facts = [build(*j) for j in JOBS]
    (HERE / "corrected_manifests_facts.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(json.dumps(facts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
