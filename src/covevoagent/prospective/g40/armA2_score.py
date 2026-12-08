#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G40 arm A2 — place each candidate substitution on the ancestral and on the era's own RBD.

Inference only: masked-marginal PLLR through the DAPT adapter, one forward pass per (background,
substitution) pair, via the same call the pipeline uses elsewhere
(`src.dms_scoring.score_single_mutation_pllr`, the path G34 arm A1 and G36 arm B used).

The DAPT channel is used because it is the only channel defined on an arbitrary background, and
because the frozen design says so. Both arms travel the identical code path, so the difference
between them is the background and nothing else.

Usage:  python armA2_score.py [--smoke N]      # writes armA2_scores.tsv
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
ROOT = REPO / "esm_ft/esm_rbd_dapt"
import sys

RBD_START = 319
FROZEN = HERE / "g40_armA2_frozen.json"
PAIRS = HERE / "armA2_pairs.tsv"
OUT = HERE / "armA2_scores.tsv"


def load_reference_rbd() -> str:
    with open(paths.reference_spike_path()) as fh:
        fh.readline()
        ref = "".join(ln.strip() for ln in fh if not ln.startswith(">"))
    return ref[RBD_START - 1:541]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()

    frozen = json.loads(FROZEN.read_text())
    ref_rbd = load_reference_rbd()
    # the background sequence is re-derived from the frozen rule's inputs (not pasted in)
    import pickle
    from covevoagent.prospective.g39_sequence_risk import evaluate_g39 as G39
    with open(paths.output_dir() / "prospective/prospective_leg/g39_sequence_risk/contemporaneous_haplotype_month_counts.pkl", "rb") as fh:
        blob = pickle.load(fh)
    import collections
    win = frozen["design"]["background_months"]
    tally = collections.Counter()
    for seq, months in blob["counts"].items():
        tally[seq] += sum(months.get(m, 0) for m in win)
    bg_seq = tally.most_common(1)[0][0]
    assert sum(1 for a, b in zip(bg_seq, ref_rbd) if a != b) == len(frozen["design"]["background_mutations_vs_wuhan"]), \
        "re-derived background differs from the frozen one — refusing to score"

    pairs = list(csv.DictReader(open(PAIRS), delimiter="\t"))
    print(f"pairs: {len(pairs)}; background re-derived and matching the frozen record")

    import torch
    from covevoagent.models.dms_scoring import MutationSpec, score_single_mutation_pllr
    from covevoagent.models.model import maybe_load_adapter, load_mlm_model, load_tokenizer
    from covevoagent.surveillance.score_mutations import BASE_MODEL, DAPT_ADAPTER

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    tok = load_tokenizer(BASE_MODEL)
    model = maybe_load_adapter(load_mlm_model(BASE_MODEL), str(DAPT_ADAPTER), is_trainable=False)
    model = model.to(device).eval()
    if device == "cuda":
        model = model.to(torch.bfloat16)

    rows, t0 = [], time.time()
    for i, p in enumerate(pairs):
        pos, mut, wt = int(p["position"]), p["mut_aa"], p["wt_aa"]
        rel = pos - RBD_START
        spec = MutationSpec(wt_aa=wt, position_1based=rel + 1, mut_aa=mut)
        arm = {}
        for name, bg in (("ancestral", ref_rbd), ("background", bg_seq)):
            if bg[rel] == mut:
                arm[name] = None                     # already the mutant residue: no substitution to score
                continue
            seq = bg[:rel] + mut + bg[rel + 1:]
            arm[name] = round(score_single_mutation_pllr(model, tok, seq, spec, device), 6)
        rows.append({**p, "ancestral_pllr": arm["ancestral"], "background_pllr": arm["background"]})
        if args.smoke and i + 1 >= args.smoke:
            dt = time.time() - t0
            print(f"SMOKE: {i+1} pairs in {dt:.1f}s = {dt/(i+1):.2f}s/pair per 2 backgrounds "
                  f"-> {len(pairs)} pairs ≈ {dt/(i+1)*len(pairs)/60:.1f} min")
            print(" sample:", rows[:2])
            return 0
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.name} ({len(rows)} pairs) in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
