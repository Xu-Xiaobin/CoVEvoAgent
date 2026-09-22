#!/usr/bin/env python
"""G27 v3 - pre-registration rebuilt on CORRECTED window labels.

Why v3 exists (AMENDMENT_2026-09-15.md): the window pipelines stripped alignment gaps before indexing
positions, so in the batch that defined v2's candidate universe 269 of 389 distinct tokens were
shifted or spurious (report §31.1). Stratum B is the decisive layer of this design, and 66 of its 89
members sat at positions >= 484 — the shifted zone. v3 re-derives the window side from the corrected
token rebuild and changes NOTHING else: same assets, same windows, same endpoints, same statistics,
same stop-losses. The v2 evaluation must still be reported (v2 stop-loss L4 / §9 immutability).

Difference from v2, stated precisely:
  * window corpus: primary = the corrected FULL export (131,381 QC-passed sequences >= 2025-07-10);
    the corrected first-pass batch (3,092 rows) is carried as a continuity column.
  * window tokens, carriers, carry-forward frequencies and phi >= 0.9 blocks are recomputed from
    corrected labels; stratum A (the 552 train-era mutations and their frozen 2022-12 scores) is
    unchanged, and its label sanity was re-checked (no excess of the shift signature).
  * everything else is copied verbatim from frozen_predictions_v2.json.

Outputs: frozen_predictions_v3.json, MANIFEST_V3.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from covevoagent import paths

REPO = paths.repo_root()
ROOT = REPO / "esm_ft/esm_rbd_dapt"
HERE = Path(__file__).resolve().parent
LEG = paths.output_dir() / "prospective/prospective_leg"

BASE_MODEL = Path(str(paths.esm2_base_dir()))
DAPT_ADAPTER = ROOT / "output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter"
V3_MODEL_DIR = ROOT / "output/dms_sft/dms_sft_v3_muteffect_20260624_1529"
V3_CONFIG = ROOT / "configs/train_dms_sft_v3_muteffect.yaml"
ESCAPE_CSV = paths.data_dir() / "dms/Starr_LYCoV1404_escape_format_data_v2.csv"
DMS_V3_TRAIN = ROOT / "prepared/dms_v3/dms_v3_train.tsv"
REF_RBD_TSV = ROOT / "prepared/full_seqid_aligned/rbd_train.drop56.tsv"
G11_MERGED = ROOT / "output/fitness_forecast/fitness_forecast_merged.tsv"
POWER_PROBE = LEG / "planning_power_probe.json"
V2_PAYLOAD = LEG / "prereg_v2/frozen_predictions_v2.json"
MANIFEST_FULL = HERE / "batch_manifest_corrected_full.tsv"
MANIFEST_FIRST = HERE / "batch_manifest_corrected.tsv"
SCORES_FULL = HERE / "scores_corrected_full/scores.tsv"
SCORES_FIRST = HERE / "scores_corrected_firstpass/scores.tsv"

PREREG_WINDOW = ("2025-07-10", "2026-09-01")
OUTCOME_WINDOW = ("2026-09-12", "2027-03-31")
BLOCK_PHI = 0.9
MIN_EVALUABLE_SEQUENCES = 500


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return "unknown"


def asset(p: Path, role: str) -> dict:
    try:
        rel = str(p.relative_to(REPO))
    except ValueError:
        rel = str(p)          # frozen assets outside the repo (e.g. the HF backbone)
    return {"role": role, "path": rel, "sha256": sha256_of(p) if p.exists() else None,
            "exists": p.exists()}


def zrefs(g11: list[dict]) -> dict:
    out = {}
    for col in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"):
        v = np.array([float(r[col]) for r in g11], dtype=float)
        s = v.std(ddof=0)
        out[col] = {"mean": round(float(v.mean()), 6), "std": round(float(s if s > 0 else 1.0), 6)}
    return out


def cooccurrence_blocks(seqs, mutations, phi=BLOCK_PHI):
    idx = {m: i for i, m in enumerate(mutations)}
    M = np.zeros((len(seqs), len(mutations)), dtype=np.int8)
    for i, ms in enumerate(seqs):
        for m in ms:
            if m in idx:
                M[i, idx[m]] = 1
    C = np.corrcoef(M.astype(float), rowvar=False) if len(mutations) > 1 else np.zeros((1, 1))
    parent = list(range(len(mutations)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(len(mutations)):
        for j in range(i + 1, len(mutations)):
            if np.isfinite(C[i, j]) and C[i, j] >= phi:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    groups = {}
    for i in range(len(mutations)):
        groups.setdefault(find(i), []).append(mutations[i])
    return sorted((sorted(v) for v in groups.values()), key=lambda b: (-len(b), b[0]))


def window_side(manifest: Path, scores_path: Path, cohort: set[str]) -> dict:
    rows = list(csv.DictReader(open(manifest), delimiter="\t"))
    n_win = len(rows)
    seq_muts = [sorted(filter(None, r["mutations"].split(";"))) for r in rows]
    counts: dict = {}
    for ms in seq_muts:
        for m in ms:
            counts[m] = counts.get(m, 0) + 1
    win_muts = sorted(counts)
    novel = [m for m in win_muts if m not in cohort]
    blocks = cooccurrence_blocks(seq_muts, win_muts)
    block_of = {m: bi for bi, b in enumerate(blocks) for m in b}
    scores = {r["mutation"]: r for r in csv.DictReader(open(scores_path), delimiter="\t")}
    missing = [m for m in win_muts if m not in scores]
    return {"rows": rows, "n_win": n_win, "seq_muts": seq_muts, "counts": counts, "win_muts": win_muts,
            "novel": novel, "blocks": blocks, "block_of": block_of, "scores": scores, "missing_scores": missing}


def main() -> int:
    g11 = list(csv.DictReader(open(G11_MERGED), delimiter="\t"))
    cohort = {r["mutation"] for r in g11}
    zref = zrefs(g11)
    full = window_side(MANIFEST_FULL, SCORES_FULL, cohort)
    first = window_side(MANIFEST_FIRST, SCORES_FIRST, cohort)
    v2 = json.loads(V2_PAYLOAD.read_text())
    v2_b = {c["mutation"] for c in v2["candidate_universe"]["stratum_b_novel"]["mutations"]}

    print(f"full-export window: {full['n_win']:,} sequences, {len(full['win_muts'])} tokens, "
          f"{len(full['novel'])} novel | blocks {len(full['blocks'])}")
    print(f"first-pass window : {first['n_win']:,} sequences, {len(first['win_muts'])} tokens, "
          f"{len(first['novel'])} novel | blocks {len(first['blocks'])}")
    print(f"v2 stratum B (superseded): {len(v2_b)} | overlap with corrected B (full): {len(v2_b & set(full['novel']))}")
    print(f"v2 B members that are not a corrected token at all: {len([m for m in v2_b if m not in set(full['win_muts'])])}")

    # ---- stratum A: unchanged ----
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
            "baseline_prereg_window_freq": round(full["counts"].get(m, 0) / full["n_win"], 12),
            "prereg_window_carriers": full["counts"].get(m, 0),
            "block_id": full["block_of"].get(m, len(full["blocks"])),
        })

    def build_b(side: dict, novel: list[str]) -> list[dict]:
        out = []
        for m in novel:
            s = side["scores"][m]
            ace2, expr, esc = (float(s["v3_ACE2_binding"]), float(s["v3_RBD_expression"]),
                               float(s["v3_LY_CoV1404_escape"]))
            composite = ((ace2 - zref["ACE2_binding"]["mean"]) / zref["ACE2_binding"]["std"]
                         + (expr - zref["RBD_expression"]["mean"]) / zref["RBD_expression"]["std"]
                         + (esc - zref["LY_CoV1404_escape"]["mean"]) / zref["LY_CoV1404_escape"]["std"])
            out.append({
                "mutation": m,
                "dapt_pllr": round(float(s["dapt_pllr"]), 12),
                "raw_pllr": round(float(s["raw_pllr"]), 12),
                "v3_binding": round(ace2, 6), "v3_expression": round(expr, 6), "v3_escape": round(esc, 6),
                "v3_composite": round(composite, 6),
                "baseline_prereg_window_freq": round(side["counts"][m] / side["n_win"], 12),
                "prereg_window_carriers": side["counts"][m],
                "block_id": side["block_of"][m],
            })
        return out

    stratum_b = build_b(full, full["novel"])
    stratum_b_first = build_b(first, first["novel"])

    # extend blocks with cohort members never observed (singletons), exactly as v2 did
    blocks = [list(b) for b in full["blocks"]]
    block_of = {m: bi for bi, b in enumerate(blocks) for m in b}
    nxt = len(blocks)
    for m in sorted(cohort):
        if m not in block_of:
            block_of[m] = nxt; blocks.append([m]); nxt += 1
    for m in full["novel"]:
        if m not in block_of:
            block_of[m] = nxt; blocks.append([m]); nxt += 1
    for r in stratum_a:
        r["block_id"] = block_of[r["mutation"]]
    for r in stratum_b:
        r["block_id"] = block_of[r["mutation"]]
    block_sizes = sorted((len(b) for b in blocks), reverse=True)

    payload = {
        "prereg_version": "v3",
        "goal": "G27 - pre-registered prospective round 2, rebuilt on corrected window labels",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_head_at_build": git_head(),
        "builder": str(Path(__file__).resolve().relative_to(REPO)),
        "supersedes": {"version": "v2", "payload_sha256": v2.get("payload_sha256"),
                       "reason": ("window-side labels were shifted by one at positions >= 484 in 90.5% of "
                                  "rows (gaps stripped before indexing); 66 of v2's 89 stratum-B members sat "
                                  "in that zone. See AMENDMENT_2026-09-15.md and report §31.1."),
                       "note": ("the v2 evaluation is still to be reported on its own frozen payload once the "
                                "outcome window has data (v2 stop-loss L4 / protocol §9)")},
        "evidence_rung": "pre-registered prospective (report §17.4 rung 4)",
        "claim_boundary": (
            "This file commits predictions and an analysis plan before the outcome window exists. It asserts "
            "nothing about model performance; the evaluation is pending data. Immutable once the outcome "
            "window opens: any further change requires v4 with a written reason, and both the v2 and v3 "
            "evaluations must be reported."),
        "windows": {
            "prereg_window": {"start": PREREG_WINDOW[0], "end": PREREG_WINDOW[1],
                              "role": "candidate construction + carry-forward baseline (already observed)",
                              "n_sequences": full["n_win"], "n_mutations_observed": len(full["win_muts"]),
                              "n_sequences_first_pass_continuity": first["n_win"]},
            "outcome_window": {"start": OUTCOME_WINDOW[0], "end": OUTCOME_WINDOW[1],
                               "role": "primary evaluation window (does not exist at build time)",
                               "min_evaluable_sequences": MIN_EVALUABLE_SEQUENCES},
            "disjointness_evidence": {
                "max_collection_date_in_prereg_batch": max(r["collection_date"] for r in full["rows"]),
                "outcome_window_starts": OUTCOME_WINDOW[0],
                "note": "no sequence in the pre-registration batch is collected inside the outcome window"},
        },
        "candidate_universe": {
            "stratum_a_cohort": {
                "definition": ("single RBD substitutions observed in GISAID up to 2022-12 and carried by the G11 "
                               "forecast cohort (fitness_forecast_merged.tsv); scores frozen with the 2022-12 "
                               "models; label sanity re-checked (no excess of the shift signature)"),
                "n": len(stratum_a), "score_source": str(G11_MERGED.relative_to(REPO)), "mutations": stratum_a},
            "stratum_b_novel": {
                "definition": ("RBD substitutions observed in the pre-registration window (2025-07-10 to "
                               "2026-09-01) of the corrected QC-passed full export and absent from stratum A; "
                               "scored with the same frozen models through the deployed G16 score step; "
                               "v3_composite uses the stratum-A z-references"),
                "n": len(stratum_b), "score_source": str(SCORES_FULL.relative_to(REPO)), "mutations": stratum_b},
            "stratum_b_novel_first_pass_continuity": {
                "definition": ("the same determination on the corrected first-pass batch (the corpus v2 used), "
                               "carried so the two evaluations can be compared like for like"),
                "n": len(stratum_b_first), "score_source": str(SCORES_FIRST.relative_to(REPO)),
                "mutations": stratum_b_first},
            "overlap_note": (f"{len(full['win_muts'])} corrected mutations were observed in the pre-registration "
                             f"window; {len(full['win_muts']) - len(full['novel'])} belong to stratum A and "
                             f"{len(full['novel'])} are stratum B (disjoint by construction)"),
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
            asset(ESCAPE_CSV, "LY-CoV1404 escape table (site priors)"),
            asset(DMS_V3_TRAIN, "v3 label statistics (train split)"),
            asset(REF_RBD_TSV, "reference RBD (Wuhan-Hu-1 EPI_ISL_402124)"),
        ],
        "candidate_inputs": [
            asset(MANIFEST_FULL, "CORRECTED pre-registration window manifest (full export, column->position labels)"),
            asset(SCORES_FULL, "corrected per-mutation scores (deployed G16 score step)"),
            asset(MANIFEST_FIRST, "CORRECTED first-pass manifest (continuity)"),
            asset(SCORES_FIRST, "corrected first-pass scores (continuity)"),
            asset(G11_MERGED, "G11 cohort table with frozen 2022-12 scores and baselines"),
            asset(POWER_PROBE, "sizing probe (block structure) referenced by the protocol"),
        ],
        "z_references": zref,
        "blocks": {"method": f"phi >= {BLOCK_PHI} co-occurrence over corrected pre-registration-window sequences (union-find)",
                   "n_blocks": len(blocks), "largest_block": block_sizes[0] if block_sizes else 0,
                   "n_blocks_with_size_ge_2": int(sum(1 for s in block_sizes if s >= 2)),
                   "sizes_top10": block_sizes[:10], "blocks": blocks},
        # endpoints / metrics / statistics / stop-loss / verdict table: carried verbatim from v2
        "endpoints": v2["endpoints"],
        "metric_definitions": v2["metric_definitions"],
        "statistics": v2["statistics"],
        "stop_loss": v2["stop_loss"],
        "verdict_table": v2["verdict_table"],
        "evaluation_protocol": {
            "command": "python agent/prospective_leg/prereg_v3/evaluate_prereg_v3.py --manifest <batch>/g16/batch_manifest.tsv --label primary",
            "labels": ["primary", "rehearsal", "rehearsal_split"],
            "note": "the evaluator refuses to run unless the payload matches MANIFEST_V3.sha256",
        },
        "provenance_note": ("strata, carriers, carry-forward frequencies and blocks are recomputed from the "
                            "corrected token rebuild (explicit column -> reference-position mapping, deletions "
                            "recorded); stratum A and all frozen scores are unchanged assets"),
    }
    # the hash is computed over the payload WITHOUT an embedded hash key (v2 convention: the hash lives
    # only in the manifest, so the evaluator can recompute it from the file verbatim)
    payload_hash = hashlib.sha256(
        json.dumps({k: v for k, v in payload.items() if k != "created_utc"},
                   sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    (HERE / "frozen_predictions_v3.json").write_text(json.dumps(payload, indent=1) + "\n")
    lines = [f"{payload_hash}  frozen_predictions_v3.json  (payload_sha256; created_utc excluded from the hash)"]
    for group in ("model_versions", "scoring_inputs", "candidate_inputs"):
        for a in payload[group]:
            if a.get("sha256"):
                lines.append(f"{a['sha256']}  {a['path']}")
    lines.append(f"{sha256_of(HERE / 'build_prereg_v3.py')}  agent/prospective_leg/prereg_v3/build_prereg_v3.py")
    (HERE / "MANIFEST_V3.sha256").write_text("\n".join(lines) + "\n")
    print(json.dumps({"stratum_a": len(stratum_a), "stratum_b_v3": len(stratum_b),
                      "stratum_b_v3_first_pass": len(stratum_b_first), "blocks": len(blocks),
                      "payload_sha256": payload_hash[:16] + "...",
                      "missing_scores": full["missing_scores"][:5]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
