#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G40 arm A2 — background-aware scoring in the contemporaneous era: freeze the design first.

**What is tested.** G34 arm A1 (PLLR on the then-dominant RBD) and G36 arm B (the same frame in the
2025 era) both came back without an increment: A1 beat the ancestral frame at 4/4 old origins but lost
to the 8-week growth baseline everywhere, and arm B moved the ranking by Δρ = +0.0011 and was *worse*
on the re-anchored subset. What was never run is the **v3 side** of background awareness (A2), because
the v3 head exists only for Wuhan_Hu_1 / Omicron_BA1 / Omicron_BA2 (the ceiling is recorded in
`agent/g34_background/background_reference.json`) and no trained background covers 2025. A2 is
therefore run here in the only bounded form the model admits:

  * the **sequence-level** question from G39 is asked again, on the contemporaneous candidates, with
    the substitution placed on the 2025 era's own modal RBD background instead of the ancestral one;
  * the same channel and the same pairing, so the two arms differ in the background and nothing else.

**What is deliberately NOT tested** (stated, not worked around): a v3-background switch to the 2025
era. It has no trained target; pretending otherwise would mean evaluating the head out of distribution
and calling the result a background effect. G34's recorded scope decision stands.

**Declared before any score is computed.** Channel = DAPT masked-marginal PLLR; aggregation = mean over
the candidate's mutations (the G39 A1 shape, one channel); candidates = the G39 contemporaneous cohort
(identical set in both arms); background = modal RBD haplotype over the three months ending at the
origin, taken from the same contemporaneous table G39 built; metric = Spearman(score, fate) with a
**paired** bootstrap over candidate haplotypes; stop-loss R1 = if the paired CI of
(background − ancestral) includes 0, nothing ships and the negative is published.

Usage:  python armA2_freeze.py            # writes g40_armA2_frozen.json + candidates + MANIFEST
        python armA2_freeze.py --check
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent

from covevoagent.prospective.g39_sequence_risk import evaluate_g39 as G39  # noqa: E402

FROZEN = HERE / "g40_armA2_frozen.json"
MANIFEST = HERE / "MANIFEST_ARMA2.sha256"
CANDIDATES = HERE / "armA2_candidates.tsv"
G39_TABLE = paths.output_dir() / "prospective/prospective_leg/g39_sequence_risk/contemporaneous_haplotype_month_counts.pkl"
G39_FROZEN = paths.output_dir() / "prospective/prospective_leg/g39_sequence_risk/g39_frozen.json"
REF_FASTA = paths.reference_spike_path()

ORIGIN = "2025-07"
BACKGROUND_MONTHS = 3          # the modal haplotype over the three months ending at the origin
DISCOVERY_MONTHS, FATE_MONTHS = 3, 12
MIN_SEEN, RARE = 2, 0.01


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_head() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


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

    g39_frozen = json.loads(G39_FROZEN.read_text())
    ch, _, _ = G39.build_mutation_channels(g39_frozen)
    ref_rbd = G39.reference_rbd()
    import pickle
    with open(G39_TABLE, "rb") as fh:
        blob = pickle.load(fh)
    totals, counts = blob["totals"], blob["counts"]

    pre = G39.months_ending_at(ORIGIN, DISCOVERY_MONTHS)
    fate = G39.months_between(ORIGIN, FATE_MONTHS)
    pre_total = sum(totals.get(m, 0) for m in pre) or 1
    fate_total = sum(totals.get(m, 0) for m in fate) or 1

    # ---- the frozen background: modal RBD haplotype over the three months ending at the origin
    bg_window = G39.months_ending_at(ORIGIN, BACKGROUND_MONTHS)
    tally = collections.Counter()
    for seq, months in counts.items():
        tally[seq] += sum(months.get(m, 0) for m in bg_window)
    bg_seq, bg_n = tally.most_common(1)[0]
    diffs = [f"{ref_rbd[i]}{G39.RBD_START + i}{bg_seq[i]}"
             for i in range(len(ref_rbd)) if bg_seq[i] != ref_rbd[i]]

    # ---- candidates: G39's contemporaneous cohort, unchanged
    recs = G39.haplotype_records(blob, ch, ref_rbd)
    rows, mutations = [], set()
    for r in recs:
        seen = sum(r["months"].get(m, 0) for m in pre)
        if seen < MIN_SEEN or r["covered"] < 2 or seen / pre_total > RARE:
            continue
        past = {m: c for m, c in r["months"].items() if m <= ORIGIN}
        peak_past = max((past[m] / (totals.get(m) or 1) for m in past), default=0.0)
        last3 = G39.months_ending_at(ORIGIN, 3)
        rec = [r["months"].get(m, 0) / (totals.get(m) or 1) for m in last3]
        fate_peak = max((r["months"].get(m, 0) for m in fate), default=0) / fate_total
        covered = [m for m in r["muts"] if ch.get(m, {}).get("risk_z") is not None]
        rows.append({"seq": r["seq"], "fate": fate_peak, "peak_past": peak_past,
                     "recent_growth": (rec[-1] - rec[0]) if len(rec) >= 2 else 0.0,
                     "n_mut": len(r["muts"]), "n_covered": len(covered),
                     "mutations": ";".join(sorted(covered))})
        mutations.update(covered)

    # a substitution can only be placed on the background if its own residue differs from the mutant
    pairs = []
    for m in sorted(mutations):
        pos = int(m[1:-1]); wt, mut = m[0], m[-1]
        bg_aa = bg_seq[pos - G39.RBD_START]
        pairs.append({"mutation": m, "position": pos, "wt_aa": wt, "mut_aa": mut,
                      "background_aa": bg_aa, "reanchored": int(bg_aa != wt),
                      "skipped_mutant_on_background": int(bg_aa == mut)})

    with open(CANDIDATES, "w", newline="") as fh:
        import csv
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    frozen = {
        "prereg_version": "g40-armA2-v1",
        "goal": "G40 arm A2 - background-aware scoring in the contemporaneous era (bounded form)",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_head_at_build": repo_head(),
        "builder": "agent/prospective_leg/g40/armA2_freeze.py",
        "claim_boundary": ("Design frozen before any background score is computed. Asserts nothing about "
                           "performance; immutable without a new version and a written reason."),
        "why_bounded": {
            "v3_target_ceiling": ["Wuhan_Hu_1", "Omicron_BA1", "Omicron_BA2"],
            "recorded_decision": ("a v3-background switch to the 2025 era has no trained target "
                                  "(agent/g34_background/background_reference.json); it is a considered "
                                  "scope decision, not an omission, and evaluating the head out of "
                                  "distribution would not be a background effect"),
            "what_is_run_instead": ("the same sequence-level question with the substitution placed on the "
                                    "era's own modal RBD, through the inference path that accepts any "
                                    "background"),
        },
        "prior_expectation": {
            "G34_A1": "background beats ancestral at 4/4 old origins, loses to the 8-week growth baseline everywhere",
            "G36_armB": "2025 era: delta-rho = +0.0011; worse on the re-anchored subset (0.084 vs 0.398); LB1 and LB2 fired",
            "reading": "the prior is unfavourable and the stop-loss is written accordingly",
        },
        "design": {
            "origin": ORIGIN,
            "background_rule": ("modal RBD haplotype over the three months ending at the origin, from the "
                                "same contemporaneous table G39 built; ties by lexicographic order"),
            "background_months": bg_window,
            "background_counts": bg_n,
            "background_mutations_vs_wuhan": diffs,
            "channel": "dapt_pllr (masked-marginal PLLR through the DAPT adapter)",
            "aggregation": "mean over the candidate's covered mutations (the G39 A1 shape, one channel)",
            "arms": ["ancestral (Wuhan RBD)", "background (2025 modal RBD)"],
            "identical_inputs": "same candidates, same mutation sets, same channel, same pairing - the arms differ in the background only",
            "metric": "Spearman(score, fate) with a paired bootstrap over candidate haplotypes",
            "endpoints": {"primary": "delta_rho = rho(background) - rho(ancestral) with a paired 95% CI",
                          "secondary": ["rho per arm and its CI", "recall@10 per arm vs the prevalence baseline",
                                        "the re-anchored stratum (candidates carrying >=1 re-anchored substitution)"]},
            "baselines": ["peak frequency so far", "recent growth", "mutation count"],
        },
        "stop_loss": [
            {"id": "R1", "rule": "if the paired CI of delta_rho includes 0, the background-aware score is "
                                 "not shipped and the negative is published"},
            {"id": "R2", "rule": "if the background arm is worse on the re-anchored stratum, the mechanism "
                                 "does not transfer to this era and that is stated explicitly"},
            {"id": "R3", "rule": "no re-tuning after the numbers are seen; the background is frozen above"},
        ],
        "counts": {"n_candidates": len(rows), "n_distinct_mutations": len(mutations),
                   "n_pairs_scored": len(pairs), "n_reanchored": sum(p["reanchored"] for p in pairs),
                   "n_skipped_mutant_on_background": sum(p["skipped_mutant_on_background"] for p in pairs)},
        "inputs": [
            {"path": str(G39_TABLE.relative_to(REPO)), "sha256": sha256(G39_TABLE),
             "role": "G39 contemporaneous haplotype x month table"},
            {"path": str(G39_FROZEN.relative_to(REPO)), "sha256": sha256(G39_FROZEN),
             "role": "G39 frozen payload (frame and families)"},
            {"path": str(REF_FASTA.relative_to(REPO)), "sha256": sha256(REF_FASTA),
             "role": "Wuhan reference spike (the ancestral arm)"},
        ],
    }
    FROZEN.write_text(json.dumps(frozen, indent=1) + "\n")
    with open(CANDIDATES, "a", newline="") as fh:
        pass
    import csv as _csv
    with open(HERE / "armA2_pairs.tsv", "w", newline="") as fh:
        w = _csv.DictWriter(fh, delimiter="\t", fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)
    lines = [f"{r['sha256']}  {r['path']}" for r in frozen["inputs"]]
    lines.append(f"{sha256(CANDIDATES)}  agent/prospective_leg/g40/armA2_candidates.tsv")
    lines.append(f"{sha256(HERE / 'armA2_pairs.tsv')}  agent/prospective_leg/g40/armA2_pairs.tsv")
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(json.dumps(frozen["counts"], indent=1))
    print("background differs from Wuhan at", len(diffs), "positions:",
          ", ".join(diffs[:12]), "...")
    print("wrote g40_armA2_frozen.json, armA2_candidates.tsv, armA2_pairs.tsv, MANIFEST_ARMA2.sha256")
    return 0


if __name__ == "__main__":
    sys.exit(main())
