#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G40 serology arm — make the serum channel an explicit output, and test it against a sequence control.

**The gap, as G40 recorded it.** Serum neutralisation is the project's independent validation channel
(Wilks 2023 ID50; Grewar 2024 antigenic distances) but it has never been an *output* of the loop: the
map is validated on the training-era haplotype set and nothing emits "how far has this variant moved in
antigenic space". The plan's honest expectation was negative, because the sequence-only control is
strong — at macro level Grewar's embedding rho of 0.886 sits next to a BLOSUM control of 0.777.

**What is frozen here.** The question, the two panels, the distance definitions, the baselines, and the
stop-loss — before any correlation is computed.

**The question.** Does an embedding-based antigenic distance between variants carry information beyond
a sequence-identity distance computed on *the same pairs of the same sequences*? Everything is paired:
same variants, same haplotype assignments, same pairs. That is what makes it a comparison rather than a
reproduction.

Usage:  python armS_freeze.py [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
FROZEN = HERE / "g40_serology_frozen.json"
MANIFEST = HERE / "MANIFEST_SEROLOGY.sha256"

EMB = paths.output_dir() / "antigenic_cartography/haplotype_embeddings_meanpool.npy"
HAP_IDS = paths.output_dir() / "antigenic_cartography/haplotype_ids.txt"
HAP_SUM = paths.cache_dir() / "data_processing/step8_phylogeny/step8_haplotype_summary.tsv"
HAP_FASTA = paths.cache_dir() / "data_processing/step8_phylogeny/step8_spike_haplotypes_aligned.fasta"
REF_FASTA = paths.output_dir() / "surveillance_loop/reference_spike.fasta"
WILKS = paths.data_dir() / "G12_19/wilks2023_acorg/raw_data/titerdata.csv"
GREWAR = paths.output_dir() / "antigenic_cartography_v2/g23_p2_titers.json"
BUILD_MAP = REPO / "esm_ft/esm_rbd_dapt/scripts/build_antigenic_map.py"

RBD_START, RBD_END = 319, 541


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def titer_lineage_map() -> dict:
    """Read TITER_LINEAGE_MAP out of the script that defines it (no copy, no drift)."""
    s = BUILD_MAP.read_text()
    body = re.search(r"TITER_LINEAGE_MAP = \{(.*?)\n\}", s, re.S).group(1)
    out = {}
    ns = {}
    for line in body.splitlines():
        line = line.split("#")[0].strip().rstrip(",")
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[eval(k.strip(), {}, {})] = eval(v.strip(), {}, {})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        frozen = json.loads(FROZEN.read_text())
        bad = [r["path"] for r in frozen["inputs"]
               if not (REPO / r["path"]).exists() or sha256(REPO / r["path"]) != r["sha256"]]
        print(f"{len(frozen['inputs']) - len(bad)}/{len(frozen['inputs'])} inputs intact")
        for b in bad:
            print("  !", b)
        return 1 if bad else 0

    tmap = titer_lineage_map()
    frozen = {
        "prereg_version": "g40-serology-v1",
        "goal": "G40 serology arm - an explicit antigenic-displacement output, tested against a sequence control",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_head_at_build": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                             capture_output=True, text=True).stdout.strip(),
        "builder": "agent/prospective_leg/g40/armS_freeze.py",
        "claim_boundary": ("Frozen before any distance matrix or correlation is computed. Asserts nothing "
                           "about performance. Immutable without a new version and a written reason."),
        "why": {
            "gap": ("serum data is validated on the training-era haplotype set but no artifact emits a "
                    "per-variant antigenic displacement; the loop has no serum channel at all"),
            "prior": ("Grewar 2024 macro distance: embedding rho 0.886 against a BLOSUM control of 0.777, "
                      "so the honest expectation is that a sequence-identity distance already carries "
                      "most of the signal"),
        },
        "question": ("does the embedding distance between two variants carry information beyond a "
                     "sequence-identity distance on the SAME pairs of the SAME sequences?"),
        "design": {
            "variant_set": "the variants the serum panels themselves define (no variant is added or dropped except by data availability, reported)",
            "antigen_representation": {
                "embedding": ("L2-normalised mean of the assigned haplotypes' mean-pool DAPT embeddings, "
                              "then cosine distance - the G12/G23 convention"),
                "sequence": ("consensus RBD (modal residue per position, alignment gaps dropped) of the "
                             "same assigned haplotypes; distance = fraction of differing positions (Hamming)"),
            },
            "baselines": ["Hamming (fraction of differing RBD positions)",
                          "BLOSUM62 (mean normalised substitution score over the RBD, sign flipped so larger = further)",
                          "zero model: distance between randomly matched haplotype centroids of the same sizes"],
            "panels": {
                "wilks2023": "ID50 titers; antigen-to-antigen titer distance = mean |log2 difference| across sera for the pair (the G23 P3 convention)",
                "grewar2024": "published antigenic distances from D614G (human and merged maps)",
            },
            "metric": "Spearman over antigen pairs; pairing identical across arms",
            "primary": "delta = rho(embedding) - rho(BLOSUM) with a paired bootstrap CI over antigen pairs",
            "secondary": ["rho(Hamming)", "the zero-model floor", "per-panel and pooled"],
        },
        "stop_loss": [
            {"id": "S1", "rule": ("if the paired CI of delta includes 0, the embedding map adds nothing "
                                  "over sequence identity: the output is downgraded to a documented "
                                  "'orientation hint' and no antigenic-displacement score ships")},
            {"id": "S2", "rule": ("if the zero model reaches the embedding's rho, the map's macro structure "
                                  "is not distinguishable from a random baseline and that is stated")},
            {"id": "S3", "rule": "no re-tuning after the numbers are seen; distances are fixed above"},
        ],
        "inputs": [
            {"path": str(EMB.relative_to(REPO)), "sha256": sha256(EMB), "role": "haplotype embeddings (mean-pool DAPT)"},
            {"path": str(HAP_IDS.relative_to(REPO)), "sha256": sha256(HAP_IDS), "role": "haplotype id order"},
            {"path": str(HAP_SUM.relative_to(REPO)), "sha256": sha256(HAP_SUM), "role": "haplotype -> dominant lineage"},
            {"path": str(HAP_FASTA.relative_to(REPO)), "sha256": sha256(HAP_FASTA), "role": "aligned haplotype sequences"},
            {"path": str(REF_FASTA.relative_to(REPO)), "sha256": sha256(REF_FASTA), "role": "Wuhan reference spike"},
            {"path": str(WILKS.relative_to(REPO)), "sha256": sha256(WILKS), "role": "Wilks 2023 ID50 titers"},
            {"path": str(GREWAR.relative_to(REPO)), "sha256": sha256(GREWAR), "role": "Grewar 2024 antigenic distances"},
            {"path": str(BUILD_MAP.relative_to(REPO)), "sha256": sha256(BUILD_MAP), "role": "source of TITER_LINEAGE_MAP"},
        ],
    }
    FROZEN.write_text(json.dumps(frozen, indent=1) + "\n")
    MANIFEST.write_text("\n".join(f"{r['sha256']}  {r['path']}" for r in frozen["inputs"]) + "\n")
    print(f"titer lineage map entries: {len(tmap)}")
    print(f"wrote {FROZEN.name} + {MANIFEST.name} ({len(frozen['inputs'])} inputs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
