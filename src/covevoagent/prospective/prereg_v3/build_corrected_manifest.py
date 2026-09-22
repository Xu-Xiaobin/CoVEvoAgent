#!/usr/bin/env python
"""G27 v3 step 0 - the corrected pre-registration manifest.

Takes the corrected token list (`fix_del483/tokens_corrected.tsv`, built from the Nextclade S
alignment with an explicit column -> position table) and writes a manifest in the exact column
format the deployed G16 `score` step reads, so the frozen scoring path can be re-run on it.
Only the `mutations` column differs from `agent/prospective_leg/g16/batch_manifest.tsv`.
"""
from __future__ import annotations

import json
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
TOKENS = paths.output_dir() / "prospective/prospective_leg/g36_contemporaneous/fix_del483/tokens_corrected.tsv"
OLD = paths.output_dir() / "prospective/prospective_leg/g16/batch_manifest.tsv"
OUT = HERE / "batch_manifest_corrected.tsv"


FULL = paths.output_dir() / "prospective/prospective_leg/full_export/g16/batch_manifest.tsv"
OUT_FULL = HERE / "batch_manifest_corrected_full.tsv"


def build(src_manifest: Path, out_path: Path, tokens_path: Path) -> dict:
    meta = {}
    with open(src_manifest) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        old_cols = head
        idx = {c: i for i, c in enumerate(head)}
        for line in fh:
            f = line.rstrip("\n").split("\t")
            meta[f[idx["sequence_id"]]] = f
    print(f"old manifest: {len(meta):,} rows, {len(old_cols)} columns")

    rows, n_blank = 0, 0
    with open(tokens_path) as fh, open(out_path, "w") as out:
        head = fh.readline().rstrip("\n").split("\t")
        ti = {c: i for i, c in enumerate(head)}
        out.write("\t".join(old_cols) + "\n")
        for line in fh:
            f = line.rstrip("\n").split("\t")
            sid = f[ti["sequence_id"]]
            base = meta.get(sid)
            if base is None:
                continue
            rec = list(base)
            toks = f[ti["tokens"]]
            rec[idx["mutations"]] = toks
            rec[idx["n_substitutions"]] = str(len([x for x in toks.split(";") if x]))
            rec[idx["n_deletions"]] = f[ti["n_del"]]
            out.write("\t".join(rec) + "\n")
            rows += 1
            n_blank += (toks == "")
    return {"source_manifest": str(src_manifest.relative_to(REPO)), "out": str(out_path.relative_to(REPO)),
            "rows": rows, "rows_with_no_substitution": n_blank, "columns": old_cols}


def main() -> int:
    facts = {
        "first_pass_window": build(OLD, OUT, TOKENS),
        "full_export_window": build(FULL, OUT_FULL, TOKENS),
        "source_tokens": str(TOKENS.relative_to(REPO)),
    }
    (HERE / "corrected_manifest_facts.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "columns"} for k, v in facts.items()
                      if isinstance(v, dict)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
