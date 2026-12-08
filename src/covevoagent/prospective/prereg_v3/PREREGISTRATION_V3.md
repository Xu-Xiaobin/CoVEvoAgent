# G27 — Pre-registration v3: prospective round 2 on corrected window labels

**Status:** frozen **before** the outcome window's sequences exist. This document and
`frozen_predictions_v3.json` (payload_sha256 `c9259980…`, recorded in `MANIFEST_V3.sha256`) are the
pre-registered prediction file required by goal §4.19 and report §17.5-P-A. They assert **nothing**
about model performance.

- Created: 2026-09-15 (build time and repo HEAD are in the payload)
- Supersedes: **v2** (`../prereg_v2/`), whose payload is untouched and whose evaluation is still owed
- Reason: window-side labels were shifted by one at positions ≥ 484 — see `../prereg_v2/AMENDMENT_2026-09-15.md`
- Evaluator: `evaluate_prereg_v3.py` (refuses to run unless the payload matches `MANIFEST_V3.sha256`)
- Protocol anchors: goal §4.19, report §17.5-P-A, report §19 (v2), report §31.1 (the defect)

## 1. What v3 changes, and what it does not

**Changes** — only the window side: candidate construction, carriers, carry-forward frequencies and the
φ ≥ 0.9 blocks are recomputed from the **corrected token rebuild** (explicit column → reference-position
mapping; deletions recorded rather than collapsing the frame). The primary window corpus is the
corrected full export (131,381 QC-passed sequences ≥ 2025-07-10, 554 distinct tokens); the corrected
first-pass batch (3,092 in-window rows, 120 tokens) is carried as a continuity stratum so v2 and v3 can
be compared like for like.

**Does not change** — the models and every frozen asset, the windows, the endpoints (P1, S1–S6), the
metric definitions, the statistics (block bootstrap B = 2,000, seed 20260914; block-level permutation
for stratum B) or the stop-loss lines L1–L5. They are carried verbatim from v2.

| | v2 | v3 |
|---|---:|---:|
| stratum A (cohort) | 552 | **552** (unchanged; label sanity re-checked — no excess of the shift signature) |
| stratum B (novel), primary corpus | 89 | **238** |
| stratum B, first-pass continuity | — | **24** |
| blocks (window + singleton cohort members) | 561 | **698** (462 window blocks) |
| payload_sha256 | `56d3a719…` | `c9259980…` |

Of v2's 89 stratum-B members, **only 24 survive** the corrected rebuild and **65 are not corrected
tokens at all** — they were products of the shift. v3's B is both clean and 2.7× larger, because the
full-export window observes many more substitutions than the thin Auger-package batch v2 used.

## 2. Question and evidence rung

**Question.** Do the framework's frozen scores identify which RBD substitutions rise in frequency in a
window that did **not exist** when the predictions were frozen?

**Rung.** 4 of the report §17.4 ladder (pre-registered prospective): the candidate universe, scores,
baselines, metrics and stop-loss lines are fixed here, and the evaluation can only run afterwards.

**Primary endpoint (P1).** Stratum A, `dapt_pllr`: Spearman against outcome-window frequency, expressed
as the **increment over the carry-forward baseline** (`baseline_prereg_window_freq`). Success = increment
> 0 with a 95% block-bootstrap CI excluding 0.

**Secondary.** S1 stratum-A p@10/20/50 for every ranking and both carry-forward baselines; S2 stratum-A
stratified outcomes (appearance / ≥ 1% / ≥ 10% / monthly dominance ≥ 0.50); S3 the increment for
`v3_composite` and `v3_fitness`; S4 stratum-B **block-level** Spearman (its pre-declared primary);
S5 stratum-B p@k and stratified outcomes; S6 stratum-B per-mutation Spearman, reported but flagged as
pseudo-replicated. S4–S6 are also reported for the first-pass continuity stratum.

## 3. Windows

| window | definition | role |
|---|---|---|
| pre-registration | collection 2025-07-10 → 2026-09-01 | candidate construction + carry-forward baseline |
| **outcome (primary)** | collection **2026-09-12 → 2027-03-31** | the evaluation window; it does not exist at freeze time |
| minimum data | ≥ 500 evaluable sequences and ≥ 5 stratum-A hits | below this the analysis is **deferred**, not redefined |

**Evaluable sequence** = QC-passed, RBD-usable sequence with collection date inside the window, built with
the same pipeline as report §12. No sequence in the pre-registration batch is collected inside the
outcome window (stop-loss L5; asserted at build time).

## 4. Stop-loss lines (carried verbatim from v2)

- **L1** P1 increment ≤ 0 or CI includes 0 → keep the triage-only positioning and report the negative.
- **L2** If p@10 of every model ranking is ≤ the carry-forward baseline's → the emergence claim is not
  upgraded under any wording.
- **L3** Fewer than 500 evaluable outcome sequences or fewer than 5 stratum-A hits → DEFER, report
  "not evaluable", thresholds unchanged.
- **L4** No post-hoc change of window, thresholds, rankings or endpoints; any change requires a further
  version with a written reason, and **the v2 and v3 evaluations are both reported**.
- **L5** The outcome window must not overlap the pre-registration batch.

## 5. Acceptance evidence (recorded at freeze time)

- Payload tamper check passes; `MANIFEST_V3.sha256` carries the payload hash and every asset hash.
- Rehearsal end-to-end: 131,381 outcome sequences, A 552, B 238, published-comparison block 16/23.
- `rehearsal_split`: 36,483 sequences (second half of the observed window).
- Re-running the rehearsal reproduces the numbers exactly, modulo the run timestamp.
- `missing_scores` is empty: every token in both strata has a frozen score from the deployed G16 score
  step run on the corrected manifest.

Rehearsals are acceptance tests of the evaluator, not evidence about the model.

## 6. What this does not claim

Nothing here is a result. In particular: no claim that the model beats prevalence; no variant-level or
sequence-level claim (G26 was negative); no claim that stratum B's endpoint is "prediction of a new
mutation" — those substitutions are already observed in the pre-registration window, so the endpoint is
*expansion*, the boundary CoVFit draws for itself; and no claim of independence across mutations, which
is exactly why the CIs are block-based.

## 7. Evaluation procedure

```bash
python agent/prospective_leg/prereg_v3/evaluate_prereg_v3.py \
    --manifest <new_batch>/g16/batch_manifest.tsv --label primary \
    --outdir agent/prospective_leg/prereg_v3/eval
```

The same command with `--label rehearsal` / `rehearsal_split` reproduces the acceptance runs recorded
above. **v2 must be evaluated on its own frozen payload as well** (v2 stop-loss L4), and both result
sets are reported side by side.
