#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G39 leg 1, step 2 — freeze the design BEFORE any sequence-level outcome is computed.

What is frozen here, and why each item is here rather than in the evaluator:

  * **the aggregation family** (§ `families`) — five rules, declared whole. The point of G39 is that
    G26 tested one rule and reported four origins with no held-out one, so a variant that looked good
    anywhere could not be checked anywhere. Fixing the family up front is what makes the later
    selection a test rather than a search.
  * **the reference frame** — per-mutation z-scores use the SAME pool statistics G26 and the deployed
    `cmd_rank` use (Wuhan_Hu_1, train+valid+test DMS predictions), so this evaluation is comparable
    with the published one and identical across both universes.
  * **origins, fit/held-out split** — 2021-06/2021-12/2022-06 fit, 2022-12 held out, plus a
    contemporaneous origin that G26 could not evaluate.
  * **candidate rule, endpoints, baselines, multiplicity handling**
  * **the stop-loss** — written down now, not after seeing the held-out numbers (G35's defect is the
    precedent: its first version produced a flattering wrong answer by admitting a cohort the goal did
    not specify).

Outcomes are **not** read here. The held-out origin and the contemporaneous universe are evaluated
exactly once by `evaluate_g39.py`, which refuses to run if this file's inputs have changed.

Usage:  python freeze_g39.py            # writes g39_frozen.json + MANIFEST_G39.sha256
        python freeze_g39.py --check    # verify nothing has moved
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
FROZEN = HERE / "g39_frozen.json"
MANIFEST = HERE / "MANIFEST_G39.sha256"

POOL_EVAL = paths.output_dir() / "dms_sft/dms_sft_v3_muteffect_20260624_1529/eval_v3_independent"
CONTRACTS = paths.data_dir() / "prepared/dms_v3"
G26_TABLE = paths.output_dir() / "reporting/seq_risk/haplotype_month_counts.pkl"
G26_REPORT = paths.output_dir() / "reporting/seq_risk/seq_risk_report.json"
CONTEMP_TABLE = HERE / "contemporaneous_haplotype_month_counts.pkl"
CONTEMP_SUMMARY = HERE / "contemporaneous_table_summary.json"
EXPORT_SCORES = paths.output_dir() / "prospective/prospective_leg/full_export/g16/scores.tsv"

ASSAYS = ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path, role: str) -> dict:
    return {"path": str(path.relative_to(REPO)), "role": role,
            "sha256": sha256(path), "size_bytes": path.stat().st_size}


def repo_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def load_pool() -> dict:
    """The deployment's reference pool: Wuhan_Hu_1 DMS predictions + PLLR, train+valid+test."""
    import csv
    preds: dict[str, dict] = {}
    for split in ("train", "valid", "test"):
        with open(POOL_EVAL / f"dms_sft_v3_predictions_{split}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["target"] != "Wuhan_Hu_1":
                    continue
                preds.setdefault(r["mutation"], {})[r["assay_name"]] = float(r["score_pred"])
    pllr: dict[str, tuple] = {}
    for split in ("train", "valid", "test"):
        with open(CONTRACTS / f"dms_v3_{split}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["target"] != "Wuhan_Hu_1":
                    continue
                pllr.setdefault(r["mutation"], (float(r["raw_esm_pllr"]), float(r["dapt_pllr"])))
    return preds, pllr


def build_frozen() -> dict:
    preds, pllr = load_pool()
    stats = {}
    for a in ASSAYS:
        vals = [preds[m][a] for m in preds if a in preds[m]]
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
        stats[a] = {"mu": mu, "sd": sd, "n": len(vals)}
    # z-references are computed over the whole pool (no filtering), exactly as
    # the archived scorer `load_wuhan_pool()` and G26's stage_analyze do.
    return {
        "prereg_version": "g39-leg1-v1",
        "goal": "G39 leg 1 - sequence-level risk: the aggregation family, frozen and evaluated once",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_head_at_build": repo_head(),
        "builder": "agent/prospective_leg/g39_sequence_risk/freeze_g39.py",
        "evidence_rung": "retrospective, held-out origin + contemporaneous universe (report 17.4 rung 3)",
        "claim_boundary": (
            "This file fixes the design before any sequence-level outcome is read. It asserts nothing "
            "about performance. Immutable: any change requires a new version and a written reason, and "
            "the evaluation of this version must still be reported."),
        "question": (
            "Does aggregating per-mutation functional scores into a per-sequence score identify the new "
            "sequences that subsequently spread - and does it add anything over 'how common has it "
            "already been'?"),
        "why_again": {
            "g26_reported": "mean_z, four origins, recall@10 = 0.0 at all four (report 15)",
            "g26_gaps": [
                "no held-out origin: a rule that looked good at one origin could not be checked anywhere",
                "candidates drawn from a 2022-and-earlier universe where the model's information about "
                "late mutations is structurally near-zero",
                "one aggregation rule; max_z was secondary only"],
            "new_test_bed": ("the contemporaneous 2024-09..2026-09 export, which G26 could not touch "
                             "because a pre-window is required before any origin"),
        },
        "comparability_check": {
            "what": ("before freezing, the G39 scoring path was run against the G26 universe and "
                     "compared with G26's published per-origin numbers (report 15) - a reproduction of "
                     "already-published results, not an outcome of this evaluation"),
            "rule": "A1 (mean risk_z) on the G26 table, same candidate rule and endpoints",
            "result": {"2021-06": {"rho": 0.0791, "g26_published": 0.0791, "n": 541},
                       "2021-12": {"rho": -0.1819, "g26_published": -0.1819, "n": 383},
                       "2022-06": {"rho": 0.1817, "g26_published": 0.1817, "n": 267},
                       "2022-12": {"rho": 0.2005, "g26_published": 0.2005, "n": 159}},
            "verdict": ("exact to four decimals at all four origins, with recall@10 = 0.00 reproduced; "
                        "the two implementations agree, so any difference later in this evaluation "
                        "comes from the new rules or the new universe, not from a different scoring path"),
        },
        "z_references": {"source": "Wuhan_Hu_1 DMS predictions, train+valid+test (the deployment's pool)",
                         "rule": "mean and population sd over the whole pool, no filtering",
                         "stats": stats, "n_pool_mutations": len(preds)},
        "reference_frame": {
            "declared": "pool",
            "why": ("A pooled mutation keeps the POOL's own per-mutation record and is never topped up "
                    "from another source. That is the frame G26 used, so the A1/incumbent arm "
                    "reproduces its published numbers exactly - which is what makes a difference in the "
                    "new rules attributable to the rules rather than to a changed frame. Mutations "
                    "outside the pool (the contemporaneous export's own) enter with all three assays, "
                    "which is their only available definition."),
            "measured_consequence": ("974 mutations are present in both sources and 290 of them have no "
                                     "escape label in the pool, so under the pool frame their risk_z is "
                                     "a two-assay mean. A frame that topped them up from the "
                                     "contemporaneous export would raise A1 at 2021-06 from 0.0791 to "
                                     "0.1054 and change the candidate set from 541 to 565 - i.e. the "
                                     "frame alone moves the incumbent across its published value."),
            "alternative_rejected": ("'deployed' (every mutation carries all three assays) is what the "
                                     "loop's own `rank` computes, but it is NOT frozen here because it "
                                     "cannot reproduce the published incumbent; it is reported as a "
                                     "sensitivity instead."),
            "defect_history": [
                "attempt 1 merged export-first with `update(pool)`: the pool's bare 'ACE2_binding' and "
                "the export's 'v3_ACE2_binding' coexisted and both entered the z-mean (290 mutations "
                "contaminated).",
                "attempt 2 added a key map but stayed export-first: same coexistence for the remaining keys.",
                "attempt 3 went pool-first but called `setdefault(m, {}).update(v)` on the pool's own "
                "dicts, mutating them in place; the symptom surfaced 290 mutations later as a corrupted "
                "frame with no visible cause.",
                "the merge now copies pool records and never writes to them, and the evaluator asserts "
                "that no pool record gained an assay (raising SystemExit if it did).",
            ],
        },
        "families": [
            {"id": "A1", "name": "mean_risk_z", "channel": "risk_z", "stat": "mean",
             "what": "the deployed composite: mean of the per-mutation z-scores over the three assays",
             "role": "incumbent (G26's primary)"},
            {"id": "A2", "name": "max_risk_z", "channel": "risk_z", "stat": "max",
             "what": "'one dangerous change is enough'",
             "role": "the aggregation proposed for a first try; G26 kept it secondary because a max "
                     "over many draws inflates with mutation count, so the count is reported as a control"},
            {"id": "A3", "name": "trimmed_mean_risk_z", "channel": "risk_z", "stat": "trimmed_mean",
             "trim_fraction": 0.1,
             "what": "risk_z mean after dropping the top and bottom decile",
             "role": "robustness against single-mutation and length artefacts"},
            {"id": "A4", "name": "mean_dapt_pllr", "channel": "dapt_pllr", "stat": "mean",
             "what": "mean DAPT PLLR over the haplotype's mutations (no assay z)",
             "role": "the single best-performing channel in every prospective leg so far (p@10 0.60 vs "
                     "composite 0.30)"},
            {"id": "A5", "name": "mean_risk_z_novel_only", "channel": "risk_z", "stat": "mean",
             "novel_only": True,
             "what": "risk_z mean restricted to mutations NOT in the reference pool (i.e. never seen in "
                     "the training-era DMS label set)",
             "role": "tests whether novelty is where the signal is (G28's decisive stratum)",
             "fallback": "if a haplotype has no novel covered mutation the rule returns null"},
        ],
        "selection": {
            "fits_on": ["2021-06", "2021-12", "2022-06"],
            "criterion": "median Spearman(score, fate) across the fit origins",
            "tie_break": ["fewer components (parsimony)", "rule id ascending"],
            "primary_rule": "selected from the fit origins only; the held-out origin is never used to choose",
            "family_reported": "every rule is reported on every bed with a block-bootstrap CI",
        },
        "origins": {
            "fit": ["2021-06", "2021-12", "2022-06"],
            "held_out": "2022-12",
            "contemporaneous": {"origin": "2025-07", "universe": "2024-09..2026-09 export",
                                "note": "G26 could not evaluate this era at sequence level"},
            "discovery_months": 3, "fate_months": 12,
        },
        "candidates": {
            "rule": "already present but rare: >= 2 observations and < 1% frequency within the three "
                    "months ending at the origin, and >= 2 covered mutations",
            "rationale": "the sequence-level analogue of the G11 rare cohort; defining candidates as "
                         "'first appearing after the origin' silently removes every eventual winner",
            "baselines_available_at_origin_only": True,
        },
        "endpoints": {
            "primary": "haplotype peak monthly frequency over the 12 months after the origin",
            "recall": "share of the realized top-5 fates inside the model's top-10 shortlist",
            "set_endpoint": "top-10 shortlist vs the haplotypes reaching >= 10% in the fate window "
                            "(Jaccard + recall)",
        },
        "baselines": [
            {"id": "B1", "name": "peak_frequency_so_far", "what": "how common it has already been"},
            {"id": "B2", "name": "recent_growth", "what": "change in frequency over the last 3 months"},
            {"id": "B3", "name": "n_mutations", "what": "mutation count (the max/trim confound control)"},
            {"id": "B4", "name": "tie_break_control",
             "what": "random tie-breaking on the score (500 draws) - the report 29 lesson that a pooled "
                     "rho difference must be shown not to come from tie handling"},
        ],
        "statistics": {
            "per_origin": "Spearman with a permutation p-value over the candidate set",
            "bootstrap": "resample candidate haplotypes with replacement, 2000 draws, 95% percentile CI",
            "block_note": "the G26 table has no phi>=0.9 block structure (that is a mutation-level "
                          "construct computed in G27/G30/G36); haplotype-level resampling is therefore "
                          "the unit here and the limitation is stated rather than implied",
            "multiplicity": "the whole family is reported with CIs; no p-value is selected after the fact",
        },
        "stop_loss": [
            {"id": "L1", "rule": "if no rule beats carry-forward (B1) with a CI excluding 0 on the "
                                 "HELD-OUT origin, the sequence-level score is not shipped"},
            {"id": "L2", "rule": "and if the same holds in the contemporaneous universe, the same "
                                 "conclusion stands there"},
            {"id": "L3", "rule": "on L1+L2 firing: publish the negative (including the recall@10 = 0.0 "
                                 "replication), keep only the documented triage label, and do not add "
                                 "rules or re-tune thresholds after seeing the held-out numbers"},
            {"id": "L4", "rule": "the reference frame (pool statistics) is fixed above; deriving them "
                                 "from the evaluated universe would make the score self-referential"},
        ],
        "inputs": [
            file_record(G26_TABLE, "G26 haplotype x month table (2021-2025 era)"),
            file_record(G26_REPORT, "G26 published per-origin results (for the comparability check)"),
            file_record(CONTEMP_TABLE, "G39 contemporaneous haplotype x month table"),
            file_record(CONTEMP_SUMMARY, "G39 contemporaneous table build summary"),
            file_record(EXPORT_SCORES, "per-mutation scores for the contemporaneous era (deployed path)"),
            file_record(POOL_EVAL / "dms_sft_v3_predictions_train.tsv", "pool: v3 predictions (train)"),
            file_record(POOL_EVAL / "dms_sft_v3_predictions_valid.tsv", "pool: v3 predictions (valid)"),
            file_record(POOL_EVAL / "dms_sft_v3_predictions_test.tsv", "pool: v3 predictions (test)"),
        ],
        "evaluation_protocol": {
            "evaluator": "agent/prospective_leg/g39_sequence_risk/evaluate_g39.py",
            "tamper_check": "the evaluator recomputes every input hash in MANIFEST_G39.sha256 and refuses "
                            "to run if one moved",
            "single_shot": "the held-out origin and the contemporaneous universe are evaluated once",
        },
    }


def write_manifest(frozen: dict):
    lines = []
    for rec in frozen["inputs"]:
        lines.append(f"{rec['sha256']}  {rec['path']}")
    (MANIFEST).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify inputs against the manifest")
    args = ap.parse_args()

    if args.check:
        frozen = json.loads(FROZEN.read_text())
        bad = []
        for rec in frozen["inputs"]:
            p = REPO / rec["path"]
            if not p.exists():
                bad.append(f"MISSING {rec['path']}")
            elif sha256(p) != rec["sha256"]:
                bad.append(f"CHANGED {rec['path']}")
        print(f"{len(frozen['inputs']) - len(bad)}/{len(frozen['inputs'])} inputs intact")
        for b in bad:
            print("  !", b)
        return 1 if bad else 0

    for p in (CONTEMP_TABLE, CONTEMP_SUMMARY):
        if not p.exists():
            raise SystemExit(f"missing input {p} - run build_contemporaneous_table.py first")
    frozen = build_frozen()
    FROZEN.write_text(json.dumps(frozen, indent=1))
    write_manifest(frozen)
    print(f"frozen -> {FROZEN.relative_to(REPO)}")
    print(f"manifest -> {MANIFEST.relative_to(REPO)} ({len(frozen['inputs'])} inputs)")
    print("z-references:", json.dumps(frozen["z_references"]["stats"], indent=1)[:400])
    payload = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    print("frozen payload sha256:", payload)


if __name__ == "__main__":
    main()
