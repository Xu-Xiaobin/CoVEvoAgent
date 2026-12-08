# G27 acceptance record — pre-registration v2

**Verdict: ACCEPTED (2026-09-14).** The pre-registration artifact is complete, deterministic,
hash-verified, tamper-evident, and its evaluator reproduces the published first-pass numbers exactly.
The outcome evaluation itself is **pending data** by construction — that is what makes this rung-4
evidence rather than a replay.

| item | value |
|---|---|
| payload | `frozen_predictions_v2.json` |
| payload_sha256 (canonical view, `created_utc` excluded; re-signed 2026-12-08, path-only) | `56d3a719cc1ad8a924d2ae36c79e4e91937ba794e9b0049aa7cf2945c854d025` |
| built (UTC) | 2026-09-14T11:37:15Z |
| repo HEAD at build | `7892e5f377ea38ac75aade9a75d9c088c669260a` |
| candidate strata | A (cohort) 552 · B (novel) 89, disjoint by construction |
| blocks (φ ≥ 0.9, frozen) | 561 (9 blocks with ≥ 2 members, largest 52; 552 singletons) |
| pre-registration window | 2025-07-10 → 2026-09-01 (3,145 sequences; 192 mutations observed) |
| outcome window (does not exist yet) | 2026-09-12 → 2027-03-31, minimum 500 evaluable sequences |
| frozen assets | 6 inference + 3 scoring inputs + 4 candidate inputs, each sha256 + mtime in `MANIFEST.sha256` |

## Acceptance checks

| # | check | method | result |
|---|---|---|---|
| T1 | completeness (goal G27 contract) | protocol + candidate universe + model versions + thresholds + metrics + stop-loss + window definitions + hash all present in the payload | **PASS** (20 payload sections; endpoints P1, S1–S6; stop-loss L1–L5; verdict table) |
| T2 | determinism / reproducibility | rebuild the payload twice and recompute the canonical hash | **PASS** — identical hash on two builds (`7636e335…`); after the 2026-12-08 path-only re-sign the canonical hash is `56d3a719…` and still matches the manifest line |
| T3 | provenance and pre-dating | every frozen asset hashed with its mtime recorded | **PASS** — latest asset mtime 2026-09-14T02:07Z; all model/scoring assets 2026-05-29 → 2026-07-15; all predate the outcome window (2026-09-12) |
| T4 | leakage audit | window disjointness; score-source provenance; baseline availability | **PASS** — max collection in the pre-registration batch is 2026-09-01 < window start 2026-09-12; all scores come from frozen assets; all baselines use pre-registration-window information only |
| T5 | evaluator correctness (rehearsal) | run the frozen evaluator on the pre-registration window and compare with the published first pass (report §12, `prospective_metrics.json`) | **PASS — 23/23 metrics match exactly** (p@10/20/50 for 5 rankings, 5 Spearman values, base rate, n sequences, n candidates) |
| T6 | full code-path rehearsal | `--label rehearsal_split`: baseline 2025-07-10→2025-12-31 (2,263 sequences) vs outcome 2026-01-01→2026-09-01 (882 sequences) | **PASS** — P1, the block bootstrap, the stratified endpoints and the stratum-B block-level path all execute and are internally consistent (point estimate inside its CI) |
| T7 | deferred path (stop-loss L3) | `--label primary` on the current batch (no sequence exists in the outcome window) | **PASS** — reports `evaluable: false`, 0 sequences, no fabricated numbers |
| T8 | tamper evidence (negative control) | copy the directory, edit one field of the payload, re-run | **PASS** — evaluator exits 1 with `TAMPER CHECK FAILED … refusing to evaluate` |

## Two defects found **by** this acceptance and fixed (both would have corrupted the primary endpoint)

1. **p@k was indexed by rank position instead of candidate position** (`hits[rank_pos[n]]` over an
   array ordered by candidate). Every p@k in the first acceptance run was wrong and roughly constant
   (0.10/0.05/0.10 across all rankings) — visible only because the rehearsal comparison scored 5/23.
   Fixed to index by candidate position; after the fix the rehearsal reaches 23/23.
2. **The block bootstrap computed ρ(model, baseline) instead of Δρ = ρ(model, outcome) − ρ(baseline,
   outcome)**, which produced a CI with the opposite sign to the point estimate (+0.19 vs −0.62 on the
   split rehearsal). Fixed; the split rehearsal now returns a CI containing the point estimate
   (−0.622, CI [−0.737, −0.475]).
3. *(minor, found by T5)* freezing baseline frequencies rounded to 6 decimals created ties among
   near-identical values and shifted two baseline Spearman values (0.195 vs 0.202). Precision raised to
   12 decimals; all 23 metrics then match.

These are recorded rather than deleted: the acceptance test exists precisely to catch this class of
error before a frozen prediction is scored against real data.

## What the acceptance rehearsal does **not** show

The `rehearsal_split` numbers are an evaluator test on **already observed** data, not model evidence,
and must not be quoted as a result. For the record they also preview why the pre-registered bar is the
carry-forward increment: on that split, stratum A carry-forward reaches ρ = 0.795 versus the model's
0.173 (Δ = −0.622, CI [−0.737, −0.475]), and stratum B block-level carry-forward reaches 0.535 versus
the model's −0.058. Stop-loss L1 would have fired. Nothing here changes any manuscript number.

## Boundaries and remaining work

- **Pending:** the outcome evaluation. Required input is a GISAID export collected ≥ 2026-09-12, built
  with the same pipeline (Nextclade 3.23.0, reference-coordinate RBD slice, ≤ 10% X).
- **Not covered:** sequence-level risk (G26 was negative), variant-frequency values (G29), and
  outcome stratification beyond the pre-declared thresholds (partly G30).
- **Audit note carried forward:** stratum A's `dapt_pllr` and stratum B's come from two different
  scoring invocations (Spearman 0.9993 on the 158 mutations scored by both; differences ≤ 0.156 from
  1/32-step quantisation). Each stratum is ranked within a single consistent source.

## Commands

```bash
python agent/prospective_leg/prereg_v2/build_prereg_v2.py                       # deterministic rebuild
python agent/prospective_leg/prereg_v2/evaluate_prereg_v2.py \
    --manifest agent/prospective_leg/g16/batch_manifest.tsv --label rehearsal --outdir .../eval
python agent/prospective_leg/prereg_v2/evaluate_prereg_v2.py \
    --manifest agent/prospective_leg/g16/batch_manifest.tsv --label rehearsal_split --outdir .../eval
python agent/prospective_leg/prereg_v2/evaluate_prereg_v2.py \
    --manifest <new_export>/g16/batch_manifest.tsv --label primary --outdir .../eval   # when data land
```
