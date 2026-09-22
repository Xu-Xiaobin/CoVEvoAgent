#!/usr/bin/env python
"""G36 step 0 - freeze the protocol: record input hashes and verify the INPUT-side facts the
protocol asserts (window sizes, mutation-universe sizes, score coverage, window disjointness,
availability weights). No outcome frequency is touched here; this runs before evaluation so the
protocol cannot be tuned on the outcome.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
MANIFEST = paths.output_dir() / "prospective/prospective_leg/full_export/g16/batch_manifest.tsv"
SCORES = paths.output_dir() / "prospective/prospective_leg/full_export/g16/scores.tsv"
LAG = paths.output_dir() / "prospective/prospective_leg/g29_frequency_forecast/availability_counts.pkl"
PAYLOAD = paths.output_dir() / "prospective/prospective_leg/prereg_v2/frozen_predictions_v2.json"
EPOCH = date(1970, 1, 1)

W1 = ("2025-07-10", "2025-12-31")
W2_PRIMARY = ("2026-01-01", "2026-07-31")
W2_FULL = ("2026-01-01", "2026-09-01")
W1S = ("2025-07-10", "2025-09-30")           # secondary origin T' = 2025-09-30
W2S = ("2025-10-01", "2026-07-31")


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wk(d: date) -> int:
    return (d - EPOCH).days // 7


def main() -> int:
    df = pd.read_csv(MANIFEST, sep="\t", dtype=str,
                     usecols=["sequence_id", "collection_date", "lineage", "mutations"])
    df["d"] = pd.to_datetime(df["collection_date"]).dt.date
    sc = pd.read_csv(SCORES, sep="\t", usecols=["mutation"])
    scored = set(sc["mutation"])
    lag = pickle.load(open(LAG, "rb"))
    counts = lag["counts"]
    payload = json.loads(PAYLOAD.read_text())
    zref = payload["z_references"]

    def universe(lo, hi):
        sub = df[(df.d >= date.fromisoformat(lo)) & (df.d <= date.fromisoformat(hi))]
        muts = {m for s in sub["mutations"].fillna("") if s for m in s.split(";")}
        return sub, muts

    w1, m1 = universe(*W1)
    w2p, m2p = universe(*W2_PRIMARY)
    w2f, m2f = universe(*W2_FULL)
    w1s, m1s = universe(*W1S)
    w2s, m2s = universe(*W2S)

    # expected-visibility weight per collection week for origin T
    def avail_by_week(T: date) -> dict:
        wT = wk(T)
        tot: dict = {}
        av: dict = {}
        for (c, l, _lid), n in counts.items():
            tot[c] = tot.get(c, 0) + n
            if l <= wT - c:
                av[c] = av.get(c, 0) + n
        return {c: (av.get(c, 0) / tot[c]) for c in tot}

    av = avail_by_week(date.fromisoformat(W1[1]))
    weeks = sorted({wk(d) for d in w1["d"]})
    eff = {c: round(av.get(c, 0.0), 6) for c in weeks}
    eff_n = sum(av.get(wk(d), 0.0) for d in w1["d"])

    facts = {
        "protocol_sha256": sha256_of(HERE / "PROTOCOL.md"),
        "inputs": {str(p.relative_to(REPO)): {"sha256": sha256_of(p), "bytes": p.stat().st_size}
                   for p in (MANIFEST, SCORES, LAG, PAYLOAD)},
        "frozen_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "windows": {
            "W1": {"range": list(W1), "n_sequences": int(len(w1)), "n_mutations": len(m1)},
            "W2_primary": {"range": list(W2_PRIMARY), "n_sequences": int(len(w2p)), "n_mutations": len(m2p)},
            "W2_full": {"range": list(W2_FULL), "n_sequences": int(len(w2f)), "n_mutations": len(m2f)},
            "W1_secondary": {"range": list(W1S), "n_sequences": int(len(w1s)), "n_mutations": len(m1s)},
            "W2_secondary": {"range": list(W2S), "n_sequences": int(len(w2s)), "n_mutations": len(m2s)},
        },
        "checks": {
            "W1_W2_disjoint": not (set(w1["sequence_id"]) & set(w2f["sequence_id"])),
            "scores_cover_W1_universe": sum(m in scored for m in m1) == len(m1),
            "scores_cover_W2_universe": sum(m in scored for m in m2f) == len(m2f),
            "n_scored_mutations": len(scored),
            "lag_table_keys": len(counts),
            "origin_week_index": wk(date.fromisoformat(W1[1])),
            "W2_primary_end_week_index": wk(date.fromisoformat(W2_PRIMARY[1])),
        },
        "availability_weights_by_collection_week": eff,
        "effective_W1_sample_size": round(eff_n, 1),
        "z_references_frozen": zref,
    }
    (HERE / "freeze_g36.json").write_text(json.dumps(facts, indent=1) + "\n")

    lines = ["# G36 frozen inputs (sha256)", ""]
    for rel, meta in facts["inputs"].items():
        lines.append(f"{meta['sha256']}  {rel}")
    lines.append(f"{facts['protocol_sha256']}  agent/prospective_leg/g36_contemporaneous/PROTOCOL.md")
    lines.append(f"{sha256_of(HERE / 'freeze_g36.py')}  agent/prospective_leg/g36_contemporaneous/freeze_g36.py")
    (HERE / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")

    print(json.dumps({"windows": facts["windows"], "checks": facts["checks"],
                      "effective_W1_sample_size": facts["effective_W1_sample_size"],
                      "availability_first_last": {str(weeks[0]): eff[weeks[0]], str(weeks[-1]): eff[weeks[-1]]}},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
