#!/usr/bin/env python
"""Verify prereg_v2/MANIFEST.sha256 without the canonical-vs-file false alarm.

Line semantics (see the manifest's own NOTE lines):
  * lines starting with '#'            -> comments
  * the line labelled 'payload_sha256' -> canonical-view hash of frozen_predictions_v2.json
                                          (computed over the payload minus `created_utc`), NOT a file hash
  * every other hash line              -> a real file hash, including amendment pointers

Exit code 0 only if every check passes. Run: python verify_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "MANIFEST.sha256"
PAYLOAD = HERE / "frozen_predictions_v2.json"


def sha_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def canonical_payload_hash() -> str:
    payload = json.loads(PAYLOAD.read_text())
    canonical = {k: v for k, v in payload.items() if k != "created_utc"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    fails, checks, skipped = [], 0, 0
    for raw in MANIFEST.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        want, path = parts[0], parts[1]
        if want == 'NOT_SHIPPED':
            # the file is deliberately not distributed; the line records why
            skipped += 1
            continue
        if "payload_sha256" in line:
            got, label = canonical_payload_hash(), "canonical payload hash"
            if got != want:
                fails.append(f"{label} MISMATCH: {want[:16]} != {got[:16]}")
            checks += 1
            continue
        p = HERE / path if not Path(path).is_absolute() else Path(path)
        if not p.exists():
            # locators may be written relative to the release root
            import os
            root = Path(os.environ.get('COVEVOAGENT_ROOT', HERE))
            alt = root / path
            if alt.exists():
                p = alt
        if not p.exists():
            fails.append(f"MISSING {path}")
            checks += 1
            continue
        got = sha_file(p)
        if got != want:
            fails.append(f"STALE {path}: manifest {want[:12]} != file {got[:12]}")
        checks += 1
    print(f"checked {checks} entries | failures: {len(fails)}")
    for f in fails:
        print("  ", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
