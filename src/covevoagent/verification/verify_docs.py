#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W5 — the verifier agent: an assertion-level audit over the whole documentation set.

G25's ledger audits **one brief**: every number in it must come from a tool call. This generalises
that to the documentation set (`report`, `goal`, `log`, both languages), which is the check that
caught the `escape_z >= 1.5` constant and the wrong PMID — both by hand. Two decidable layers, in
increasing order of strength:

  **L1 — corpus scan (wide, mechanical).** Extract every numeric token from the documents and test
  whether it occurs *anywhere* in the artifact tree. A number that appears nowhere in any artifact is
  not merely unsourced: nothing in this project could have produced it. The token volume is large
  (goal 2,800 / report 5,241 / log 6,077), so the value of L1 is compression — it reduces the surface
  to a short triage list a human can actually read. It cannot prove a number is *attached to the right
  claim*, and it says so.

  **L2 — declared claims (narrow, strong).** For key numbers that carry a claim, `claims_spec.py`
  names the artifact the number must come from; the verifier reads that artifact and fails if the
  number is absent. This is the layer that can catch a number that exists elsewhere in the repo but is
  the wrong number for its sentence.

Output: `VERIFY.md` / `VERIFY_zh.md` + `verify_report.json`. Exit code 1 if any L2 claim fails.

Run:  python verify_docs.py            (no GPU, no LLM, seconds)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
from .claims_spec import CLAIMS  # noqa: E402

DOCS = ["report/report.md", "report/report_zh.md", "report/goal.md", "report/goal_zh.md",
        "report/log.md", "report/log_zh.md"]
ARTIFACT_ROOTS = ["agent", "Agent/agentkit", "esm_ft/esm_rbd_dapt/output", "esm_ft/data_processing/output",
                  "benchmark/results", "report"]
NUMBER = re.compile(r"(?<![\w.])[-−–]?\d[\d,]*(?:\.\d+)?%?")


def strip_code(text: str) -> str:
    return re.sub(r"`[^`]*`", " ", text)


def doc_numbers(text: str) -> list[str]:
    return [m.group(0) for m in NUMBER.finditer(strip_code(text))]


def norm(tok: str) -> str:
    return tok.replace(",", "").replace("−", "-").replace("–", "-").rstrip("%")


def corpus_numbers() -> tuple[dict[str, int], list[str]]:
    """Every numeric token present in the artifact tree, with the first file that carries it."""
    index: dict[str, int] = {}
    files: list[str] = []
    for root in ARTIFACT_ROOTS:
        base = REPO / root
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.stat().st_size > 40 * 1024 * 1024:
                continue
            if p.suffix.lower() in {".png", ".pdf", ".npy", ".pkl", ".bin", ".safetensors", ".zip", ".tar"}:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            files.append(str(p.relative_to(REPO)))
            for m in NUMBER.finditer(text):
                index.setdefault(norm(m.group(0)), 1)
    return index, files


def check_claim(claim: dict) -> dict:
    artifact = REPO / claim["artifact"]
    out = {"id": claim["id"], "artifact": claim["artifact"], "expect_any": claim.get("expect_any", []),
           "status": "MISSING_ARTIFACT", "found": [], "missing": []}
    if not artifact.exists():
        return out
    text = artifact.read_text(encoding="utf-8", errors="replace") if artifact.is_file() else ""
    if not text and artifact.is_dir():
        chunks = []
        for p in artifact.rglob("*"):
            if p.is_file() and p.stat().st_size < 20 * 1024 * 1024:
                chunks.append(p.read_text(encoding="utf-8", errors="replace"))
        text = "\n".join(chunks)
    haystack = text.replace(",", "")
    found, missing = [], []
    for v in claim.get("expect_any", []):
        (found if norm(str(v)) in haystack else missing).append(v)
    out["found"], out["missing"] = found, missing
    out["status"] = "PASS" if not missing else ("PASS_ANY" if found else "FAIL")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "verify_report.json"))
    ap.add_argument("--max-list", type=int, default=60)
    args = ap.parse_args()

    index, files = corpus_numbers()
    print(f"artifact corpus: {len(files)} files, {len(index)} distinct numeric tokens")

    doc_report = {}
    for rel in DOCS:
        p = REPO / rel
        if not p.exists():
            continue
        toks = doc_numbers(p.read_text(encoding="utf-8", errors="replace"))
        unbacked = sorted({t for t in toks if norm(t) not in index})
        doc_report[rel] = {"n_tokens": len(toks), "n_distinct": len(set(toks)),
                           "n_unbacked_distinct": len(unbacked),
                           "unbacked_examples": unbacked[:args.max_list]}

    claims = [check_claim(c) for c in CLAIMS]
    failed = [c for c in claims if c["status"] == "FAIL"]
    missing_art = [c for c in claims if c["status"] == "MISSING_ARTIFACT"]
    summary = {
        "corpus": {"n_files": len(files), "n_distinct_numbers": len(index)},
        "documents": doc_report,
        "claims": {"n": len(claims), "n_pass": sum(1 for c in claims if c["status"] in ("PASS", "PASS_ANY")),
                   "n_fail": len(failed), "n_missing_artifact": len(missing_art),
                   "failed": [c["id"] for c in failed]},
        "layer_limits": {
            "L1": ("proves a number exists SOMEWHERE in the artifact tree; it cannot prove the number is "
                   "attached to the right claim, and its unbacked list is a triage aid, not a verdict"),
            "L2": ("proves a key number is present in its declared source; it cannot prove the surrounding "
                   "sentence interprets it correctly"),
        },
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "claims": claims}, indent=1),
                              encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "documents"}, indent=1))
    for rel, d in doc_report.items():
        print(f"  {rel}: {d['n_tokens']} tokens, {d['n_unbacked_distinct']} not found in any artifact "
              f"({', '.join(d['unbacked_examples'][:8])}{'…' if d['n_unbacked_distinct'] > 8 else ''})")
    return 1 if (failed or missing_art) else 0


if __name__ == "__main__":
    sys.exit(main())
