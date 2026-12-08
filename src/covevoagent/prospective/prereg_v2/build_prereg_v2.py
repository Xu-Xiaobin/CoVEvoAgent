#!/usr/bin/env python
"""G27 - build the pre-registered prospective round-2 prediction file (v2).

Freezes, BEFORE the outcome window exists:
  * the candidate universe in two pre-declared strata (cohort / novel),
  * the frozen model scores for every candidate,
  * the carry-forward baselines,
  * the phi>=0.9 co-occurrence blocks used for the block bootstrap,
  * the endpoints, metrics, statistical procedure and stop-loss lines.

Determinism: the payload hash (`payload_sha256`) is computed over a canonical
view of the payload with the volatile keys excluded, so rebuilding must
reproduce it exactly.

Outputs (in this directory):
  frozen_predictions_v2.json
  MANIFEST.sha256

Run:  python agent/prospective_leg/prereg_v2/build_prereg_v2.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from covevoagent import paths

REPO = paths.repo_root()
ROOT = REPO / "esm_ft/esm_rbd_dapt"
HERE = Path(__file__).resolve().parent
LEG = paths.output_dir() / "prospective/prospective_leg"

# ---- frozen inference assets (exactly what the deployed G16 loop imports) ----
BASE_MODEL = Path(str(paths.esm2_base_dir()))
DAPT_ADAPTER = ROOT / "output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter"
V3_MODEL_DIR = ROOT / "output/dms_sft/dms_sft_v3_muteffect_20260624_1529"
V3_CONFIG = ROOT / "configs/train_dms_sft_v3_muteffect.yaml"
ESCAPE_CSV = paths.data_dir() / "dms/Starr_LYCoV1404_escape_long_format_data_v2.csv"
DMS_V3_TRAIN = ROOT / "prepared/dms_v3/dms_v3_train.tsv"
REF_RBD_TSV = ROOT / "prepared/full_seqid_aligned/rbd_train.drop56.tsv"

# ---- frozen data inputs ----
MANIFEST = LEG / "g16/batch_manifest.tsv"
SCORES = LEG / "g16/scores.tsv"
G11_MERGED = ROOT / "output/fitness_forecast/fitness_forecast_merged.tsv"
POWER_PROBE = LEG / "planning_power_probe.json"

# ---- pre-registration constants (frozen) ----
PREREG_WINDOW = ("2025-07-10", "2026-09-01")   # candidate + carry-forward baseline window
OUTCOME_WINDOW = ("2026-09-12", "2027-03-31")  # primary evaluation window (does not exist yet)
HIT_FREQ = 0.01
STRATA_THRESHOLDS = [0.0, 0.01, 0.10]
DOMINANCE = 0.50
TOPK = [10, 20, 50]
BLOCK_PHI = 0.9
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 20260914
PERMUTATION_N = 10000
MIN_EVALUABLE_SEQUENCES = 500


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def asset(p: Path, role: str) -> dict:
    st = p.stat()
    return {
        "path": str(p),
        "role": role,
        "sha256": sha256_file(p),
        "size_bytes": st.st_size,
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def zrefs(g11: list[dict]) -> dict:
    """z-score references (mean, std ddof=0) over the 552-mutation cohort - exactly the
    transform used by scripts/analyze_fitness_forecast.py."""
    out = {}
    for col in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"):
        v = np.array([float(r[col]) for r in g11], dtype=float)
        s = v.std(ddof=0)
        out[col] = {"mean": round(float(v.mean()), 6), "std": round(float(s if s > 0 else 1.0), 6)}
    return out


def cooccurrence_blocks(seqs, mutations, phi=BLOCK_PHI):
    """Union-find blocks over phi >= threshold (identical to the sizing probe)."""
    idx = {m: i for i, m in enumerate(mutations)}
    n_seq, n_mut = len(seqs), len(mutations)
    M = np.zeros((n_seq, n_mut), dtype=np.int8)
    for i, ms in enumerate(seqs):
        for m in ms:
            M[i, idx[m]] = 1
    C = np.corrcoef(M.astype(float), rowvar=False)
    parent = list(range(n_mut))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n_mut):
        for j in range(i + 1, n_mut):
            if np.isfinite(C[i, j]) and C[i, j] >= phi:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    groups = {}
    for i in range(n_mut):
        groups.setdefault(find(i), []).append(mutations[i])
    return sorted((sorted(v) for v in groups.values()), key=lambda b: (-len(b), b[0]))


def main() -> int:
    g11 = list(csv.DictReader(open(G11_MERGED), delimiter="\t"))
    scores = {r["mutation"]: r for r in csv.DictReader(open(SCORES), delimiter="\t")}
    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))

    # ---- pre-registration window observations (candidate + carry-forward baseline) ----
    lo, hi = PREREG_WINDOW
    win = [r for r in rows if lo <= r["collection_date"] <= hi]
    n_win = len(win)
    seq_muts = [sorted(filter(None, r["mutations"].split(";"))) for r in win]
    counts = {}
    for ms in seq_muts:
        for m in ms:
            counts[m] = counts.get(m, 0) + 1
    win_muts = sorted(counts)
    cohort = {r["mutation"] for r in g11}
    novel = [m for m in win_muts if m not in cohort]

    # ---- blocks: window co-occurrence; candidates never observed = singleton ----
    blocks = cooccurrence_blocks(seq_muts, win_muts)
    block_of = {}
    for bi, b in enumerate(blocks):
        for m in b:
            block_of[m] = bi
    next_id = len(blocks)
    for r in g11:
        m = r["mutation"]
        if m not in block_of:
            block_of[m] = next_id
            blocks.append([m])
            next_id += 1
    for m in novel:
        if m not in block_of:
            block_of[m] = next_id
            blocks.append([m])
            next_id += 1

    zref = zrefs(g11)

    # ---- stratum A: the G11 train-era cohort, frozen 2022-12 scores ----
    stratum_a = []
    for r in sorted(g11, key=lambda x: x["mutation"]):
        m = r["mutation"]
        stratum_a.append({
            "mutation": m,
            "v3_fitness": round(float(r["pred_fitness"] or 0), 12),
            "v3_composite": round(float(r["pred_fitness_plus_escape"] or 0), 12),
            "dapt_pllr": round(float(r["dapt_pllr"] or 0), 12),
            "baseline_last_train_freq": round(float(r["last_train_freq"] or 0), 12),
            "baseline_train_max_freq": round(float(r["train_max_freq"] or 0), 12),
            "baseline_prereg_window_freq": round(counts.get(m, 0) / n_win, 12),
            "prereg_window_carriers": counts.get(m, 0),
            "block_id": block_of[m],
        })

    # ---- stratum B: mutations first observed in the pre-registration window ----
    stratum_b = []
    for m in novel:
        s = scores[m]
        ace2, expr, esc = (float(s["v3_ACE2_binding"]), float(s["v3_RBD_expression"]),
                           float(s["v3_LY_CoV1404_escape"]))
        composite = ((ace2 - zref["ACE2_binding"]["mean"]) / zref["ACE2_binding"]["std"]
                     + (expr - zref["RBD_expression"]["mean"]) / zref["RBD_expression"]["std"]
                     + (esc - zref["LY_CoV1404_escape"]["mean"]) / zref["LY_CoV1404_escape"]["std"])
        stratum_b.append({
            "mutation": m,
            "dapt_pllr": round(float(s["dapt_pllr"]), 12),
            "raw_pllr": round(float(s["raw_pllr"]), 12),
            "v3_binding": round(ace2, 6),
            "v3_expression": round(expr, 6),
            "v3_escape": round(esc, 6),
            "v3_composite": round(composite, 6),
            "baseline_prereg_window_freq": round(counts[m] / n_win, 12),
            "prereg_window_carriers": counts[m],
            "block_id": block_of[m],
        })

    block_sizes = sorted((len(b) for b in blocks), reverse=True)

    payload = {
        "prereg_version": "v2",
        "goal": "G27 - pre-registered prospective round 2",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_head_at_build": git_head(),
        "builder": str(Path(__file__).resolve().relative_to(REPO)),
        "evidence_rung": "pre-registered prospective (report 17.4 rung 4)",
        "claim_boundary": (
            "This file commits predictions and an analysis plan before the outcome window exists. "
            "It asserts nothing about model performance; the evaluation is pending data. Immutable: "
            "any change requires a new version (v3) with a written reason, and the v2 evaluation must "
            "still be reported."
        ),
        "windows": {
            "prereg_window": {"start": PREREG_WINDOW[0], "end": PREREG_WINDOW[1],
                              "role": "candidate construction + carry-forward baseline (already observed)",
                              "n_sequences": n_win, "n_mutations_observed": len(win_muts)},
            "outcome_window": {"start": OUTCOME_WINDOW[0], "end": OUTCOME_WINDOW[1],
                               "role": "primary evaluation window (does not exist at build time)",
                               "min_evaluable_sequences": MIN_EVALUABLE_SEQUENCES},
            "disjointness_evidence": {
                "max_collection_date_in_prereg_batch": max(r["collection_date"] for r in rows),
                "outcome_window_starts": OUTCOME_WINDOW[0],
                "note": "no sequence in the pre-registration batch is collected inside the outcome window",
            },
        },
        "candidate_universe": {
            "stratum_a_cohort": {
                "definition": ("single RBD substitutions observed in GISAID up to 2022-12 and carried by the "
                               "G11 forecast cohort (fitness_forecast_merged.tsv); scores frozen with the "
                               "2022-12 models"),
                "n": len(stratum_a),
                "score_source": str(G11_MERGED),
                "mutations": stratum_a,
            },
            "stratum_b_novel": {
                "definition": ("RBD substitutions observed in the pre-registration window (2025-07-10 to "
                               "2026-09-01) of the QC-passed prospective batch and absent from stratum A; "
                               "scored with the same frozen models; v3_composite uses the stratum-A z-references"),
                "n": len(stratum_b),
                "score_source": str(SCORES),
                "mutations": stratum_b,
            },
            "overlap_note": (str(len(win_muts)) + " mutations were observed in the pre-registration window; "
                             + str(len(win_muts) - len(novel)) + " of them belong to stratum A and "
                             + str(len(novel)) + " are stratum B (disjoint by construction)"),
        },
        "model_versions": [
            asset(BASE_MODEL / "model.safetensors", "ESM2-650M backbone (frozen)"),
            asset(BASE_MODEL / "config.json", "ESM2-650M config"),
            asset(DAPT_ADAPTER / "adapter_model.safetensors", "DAPT LoRA adapter (formal RBD line)"),
            asset(DAPT_ADAPTER / "adapter_config.json", "DAPT LoRA config"),
            asset(V3_MODEL_DIR / "dms_sft_v3_head.pt", "v3 SFT head (formal checkpoint-800)"),
            asset(V3_CONFIG, "v3 training config (feature columns / stats)"),
        ],
        "scoring_inputs": [
            asset(ESCAPE_CSV, "LY-CoV1404 DMS escape table (site priors)"),
            asset(DMS_V3_TRAIN, "v3 label statistics (train split)"),
            asset(REF_RBD_TSV, "reference RBD (Wuhan-Hu-1 EPI_ISL_402124)"),
        ],
        "candidate_inputs": [
            asset(MANIFEST, "prospective batch manifest (pre-registration window)"),
            asset(SCORES, "frozen per-mutation scores for the prospective batch"),
            asset(G11_MERGED, "G11 cohort table with frozen 2022-12 scores and baselines"),
            asset(POWER_PROBE, "sizing probe (block structure) referenced by the protocol"),
        ],
        "z_references": zref,
        "blocks": {
            "method": "phi >= " + str(BLOCK_PHI) + " co-occurrence over pre-registration-window sequences (union-find)",
            "n_blocks": len(blocks),
            "largest_block": block_sizes[0] if block_sizes else 0,
            "n_blocks_with_size_ge_2": int(sum(1 for s in block_sizes if s >= 2)),
            "sizes_top10": block_sizes[:10],
            "blocks": blocks,
        },
        "endpoints": {
            "primary": {
                "id": "P1",
                "statement": ("stratum A: Spearman rank correlation between the frozen scores and the "
                              "outcome-window frequency, expressed as the increment over the carry-forward "
                              "baseline (baseline_prereg_window_freq)"),
                "ranking": "dapt_pllr (zero-shot DAPT PLLR; the best model ranking in the first pass)",
                "success": "increment > 0 with a 95% block-bootstrap CI excluding 0",
            },
            "secondary": [
                {"id": "S1", "statement": ("stratum A: p@10/20/50 for dapt_pllr, v3_composite, v3_fitness and both "
                                           "carry-forward baselines (last train-era frequency, "
                                           "pre-registration-window frequency)")},
                {"id": "S2", "statement": ("stratum A: stratified outcomes - appearance (>=1 sequence), >=1%, >=10%, "
                                           "monthly dominance (max monthly frequency >= 0.50)")},
                {"id": "S3", "statement": "stratum A: the same increment analysis for v3_composite and v3_fitness"},
                {"id": "S4", "statement": ("stratum B (novel): block-level Spearman over phi >= 0.9 blocks between "
                                           "block-mean dapt_pllr and block-mean outcome-window frequency")},
                {"id": "S5", "statement": "stratum B: p@10/20/50 and stratified outcomes as in S1/S2"},
                {"id": "S6", "statement": ("stratum B: per-mutation Spearman, reported but flagged as "
                                           "pseudo-replicated (the sizing probe found 89 mutations in 37 blocks)")},
            ],
        },
        "metric_definitions": {
            "outcome": ("per-mutation frequency in the outcome window = carriers / evaluable sequences, where "
                        "evaluable = QC-passed, RBD-usable sequences with collection date inside the window"),
            "hit": "outcome frequency >= " + str(HIT_FREQ),
            "thresholds": STRATA_THRESHOLDS,
            "dominance": DOMINANCE,
            "topk": TOPK,
            "ranking_rule": "descending score; ties broken by mutation name ascending",
            "correlation": "Spearman (scipy.stats.spearmanr)",
        },
        "statistics": {
            "block_bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED,
                                "unit": "phi >= 0.9 co-occurrence block (frozen block ids)",
                                "ci": "95% percentile"},
            "permutation": {"n": PERMUTATION_N, "seed": BOOTSTRAP_SEED, "unit": "block-level labels (stratum B)"},
            "multiplicity": ("no correction across the secondary endpoints; the primary endpoint is single and "
                             "pre-declared, and every secondary result is reported regardless of sign"),
        },
        "stop_loss": [
            {"id": "L1", "rule": ("if the P1 increment is <= 0 or its 95% block-bootstrap CI includes 0, the "
                                  "manuscript keeps the triage-only positioning and the negative is reported")},
            {"id": "L2", "rule": ("if p@10 for every model ranking is <= the carry-forward baseline's p@10, the "
                                  "emergence claim is not upgraded under any wording")},
            {"id": "L3", "rule": ("if fewer than " + str(MIN_EVALUABLE_SEQUENCES) + " evaluable sequences fall in "
                                  "the outcome window, or stratum A yields fewer than 5 hits, the analysis is "
                                  "DEFERRED and reported as not evaluable - thresholds are not redefined")},
            {"id": "L4", "rule": ("no post-hoc change of window, thresholds, rankings or endpoints; any change "
                                  "requires prereg v3 with a written reason and the v2 evaluation still reported")},
            {"id": "L5", "rule": ("the outcome window must not overlap the pre-registration batch (collection >= "
                                  + OUTCOME_WINDOW[0] + "); an overlapping batch invalidates the analysis")},
        ],
        "verdict_table": [
            {"if": "P1 significant and positive, and S1 p@10 exceeds the carry-forward baseline",
             "then": ("the frozen ranking carries prospective information beyond prevalence - claim allowed: "
                      "'the frozen ranking anticipated expansion of pre-2023 variants'")},
            {"if": "P1 not significant, but S4/S5 (stratum B) positive at block level",
             "then": ("claim allowed: 'the frozen model discriminates among mutations first seen after 2022' - "
                      "a scoring claim, explicitly NOT a prediction-of-appearance claim")},
            {"if": "P1 and S4 both null",
             "then": "report the negative; positioning stays functional triage (report 17.5 stop-loss)"},
        ],
        "evaluation_protocol": {
            "evaluator": str((HERE / "evaluate_prereg_v2.py").relative_to(REPO)),
            "tamper_check": "the evaluator refuses to run unless this file's sha256 matches MANIFEST.sha256",
            "required_input": ("a batch manifest in the same TSV schema as g16/batch_manifest.tsv, built with the "
                               "same pipeline (Nextclade 3.23.0 alignment/translation, reference-coordinate RBD "
                               "slice, <=10% X in RBD)"),
            "reporting": "write the full result table for every endpoint regardless of sign, including null results",
        },
    }

    out = HERE / "frozen_predictions_v2.json"
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=False)
        fh.write("\n")

    canonical = {k: v for k, v in payload.items() if k not in {"created_utc"}}
    payload_hash = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    lines = [payload_hash + "  frozen_predictions_v2.json  (payload_sha256; created_utc excluded from the hash)"]
    for name in ("frozen_predictions_v2.json", "build_prereg_v2.py", "evaluate_prereg_v2.py",
                 "PREREGISTRATION.md"):
        p = HERE / name
        if p.exists():
            lines.append(sha256_file(p) + "  " + name)
    for a in payload["model_versions"] + payload["scoring_inputs"] + payload["candidate_inputs"]:
        lines.append(a["sha256"] + "  " + a["path"])
    (HERE / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")

    print(json.dumps({
        "written": str(out),
        "payload_sha256": payload_hash,
        "n_stratum_a": len(stratum_a),
        "n_stratum_b": len(stratum_b),
        "n_blocks": len(blocks),
        "largest_block": block_sizes[0] if block_sizes else 0,
        "n_prereg_window_sequences": n_win,
        "max_collection_in_batch": payload["windows"]["disjointness_evidence"]["max_collection_date_in_prereg_batch"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
