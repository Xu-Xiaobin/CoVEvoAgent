# G27 — Pre-registration v2: prospective round 2 of the CoVEvoAgent framework

**Status:** frozen and committed **before** the outcome window exists. This document and
`frozen_predictions_v2.json` constitute the pre-registered prediction file required by goal §4.19
and report §17.5-P-A. They assert **nothing** about model performance.

- Created: 2026-09-14 (build time and repo HEAD are recorded in the payload)
- Payload: `frozen_predictions_v2.json` (machine-readable; candidate lists, scores, blocks, endpoints)
- Hashes: `MANIFEST.sha256` (payload hash + every frozen asset)
- Evaluator: `evaluate_prereg_v2.py` (refuses to run if the payload hash does not match)
- Protocol anchor: goal §4.19, report §17.5-P-A; first (non-pre-registered) pass: report §12

## 1. Question and evidence rung

**Question.** Do the framework's frozen scores — the same assets that produced report §12 — carry
information about which Spike RBD substitutions rise in frequency in a window that did **not exist**
when the predictions were frozen?

**Evidence rung.** Rung 4 of the report §17.4 ladder (pre-registered prospective). The first pass
(report §12) had frozen models and a frozen protocol but no committed prediction file, so it counted
as a strict replay. This file supplies the missing commitment: the candidate universe, the scores,
the baselines, the metrics and the stop-loss lines are fixed now, and the evaluation can only be run
afterwards.

**Why this specific design.** The honest primary endpoint is *not* "does the model beat chance" — the
first pass already showed that it beats the base rate but loses to simple prevalence. The primary
endpoint here is therefore the **increment over a carry-forward prevalence baseline**, i.e. the
question a surveillance team actually faces: does the model add anything to "whatever was already
common stays common"?

## 2. Frozen assets

All inference assets are the exact files the deployed G16 loop imports; all are hashed and their
mtimes recorded in `MANIFEST.sha256` / the payload (every one predates the outcome window by weeks to
months):

| role | asset |
|---|---|
| backbone | `esm2_t33_650M_UR50D/model.safetensors` + `config.json` |
| domain adaptation | `output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter` (LoRA, formal RBD line) |
| supervised head | `output/dms_sft/dms_sft_v3_muteffect_20260624_1529/dms_sft_v3_head.pt` (formal v3, checkpoint-800) + `configs/train_dms_sft_v3_muteffect.yaml` |
| scoring inputs | LY-CoV1404 DMS escape table (site priors); `prepared/dms_v3/dms_v3_train.tsv` (label statistics); `prepared/full_seqid_aligned/rbd_train.drop56.tsv` (Wuhan-Hu-1 reference RBD) |
| candidate inputs | `agent/prospective_leg/g16/batch_manifest.tsv`; `agent/prospective_leg/g16/scores.tsv`; `output/fitness_forecast/fitness_forecast_merged.tsv` |
| design basis | `agent/prospective_leg/planning_power_probe.json` (block structure / power probe) |

No retraining, no threshold tuning, no re-scoring with a different recipe is permitted between this
freeze and the evaluation.

## 3. Candidate universe (two disjoint, pre-declared strata)

**Stratum A — cohort (n = 552).** The G11 train-era cohort: single RBD substitutions observed in
GISAID up to 2022-12, with frozen 2022-12 scores (`dapt_pllr`, `v3_fitness`, `v3_composite`).
Rankings: `dapt_pllr` (primary; best model ranking in the first pass), `v3_composite`, `v3_fitness`.

**Stratum B — novel (n = 89).** RBD substitutions observed in the pre-registration window
(2025-07-10 → 2026-09-01) of the QC-passed prospective batch that are **absent** from stratum A,
scored with the same frozen assets. Because the v3 composite is a z-sum, its z-references are the
stratum-A cohort statistics (frozen in the payload), so both strata live on one scale.

Of the 192 mutations observed in the pre-registration window, 103 belong to stratum A and 89 are
stratum B. The two strata are disjoint by construction; each is analysed separately and never pooled.

**Blocks (correlation structure).** φ ≥ 0.9 co-occurrence blocks over the pre-registration-window
sequences: the 192 observed mutations collapse into **112 blocks** (largest 52, mean window frequency
90.7%); the 89 novel mutations into **37 blocks** (largest 45). Cohort members never observed in the
window are singleton blocks. Block ids are frozen in the payload and are the resampling unit for all
confidence intervals, so nominal n is never reported as if it were independent evidence.

## 4. Windows

| window | definition | role |
|---|---|---|
| pre-registration | collection 2025-07-10 → 2026-09-01 (3,145 QC-passed sequences) | candidate construction + carry-forward baseline |
| **outcome (primary)** | collection **2026-09-12 → 2027-03-31** | the evaluation window; it does not exist at freeze time |
| minimum data | ≥ 500 evaluable sequences in the outcome window; ≥ 5 stratum-A hits | below this the analysis is **deferred**, not redefined |

**Disjointness evidence.** The last collection date in the pre-registration batch is 2026-09-01, which
is before the outcome window starts (2026-09-12); no sequence used to build or score candidates can be
counted as an outcome. An overlapping batch invalidates the analysis (stop-loss L5).

**Evaluable sequence** = QC-passed, RBD-usable sequence with collection date inside the window, built
with the same pipeline as §12 (Nextclade 3.23.0 alignment/translation, reference-coordinate RBD slice,
≤ 10% X in the RBD).

## 5. Endpoints (fixed)

**Primary (P1).** Stratum A, `dapt_pllr`: Spearman against outcome-window frequency, expressed as the
**increment over the carry-forward baseline** (`baseline_prereg_window_freq`). Success = increment > 0
with a 95% block-bootstrap CI excluding 0.

**Secondary.** S1 stratum-A p@10/20/50 for every ranking and both carry-forward baselines; S2 stratum-A
stratified outcomes (appearance ≥ 1 sequence / ≥ 1% / ≥ 10% / monthly dominance ≥ 0.50); S3 the same
increment analysis for `v3_composite` and `v3_fitness`; S4 stratum-B **block-level** Spearman between
block-mean `dapt_pllr` and block-mean outcome (the pre-declared primary for stratum B); S5 stratum-B
p@k and stratified outcomes; S6 stratum-B per-mutation Spearman, reported but flagged as
pseudo-replicated.

**Baselines.** Carry-forward = the mutation's frequency in the pre-registration window (strongest
trivial baseline, available at prediction time); last train-era frequency (2022-12); train-era maximum
frequency. Baselines are computed from information available at prediction time only.

**Metric definitions.** Outcome frequency = carriers / evaluable sequences. Hit = frequency ≥ 1%.
Ranking rule = descending score, ties broken by mutation name ascending. Correlation = Spearman
(`scipy.stats.spearmanr`). Non-pre-declared k values (100/200) are reported only for continuity with
the first pass and are labelled as such.

## 6. Statistics

Block bootstrap over the frozen φ ≥ 0.9 blocks, B = 2,000, seed 20260914, 95% percentile CI; the
increment's CI is the percentile interval of (ρ_model − ρ_baseline) recomputed in every resample.
Stratum-B permutation test over block-level labels, 10,000 draws, same seed. No multiplicity correction
across secondary endpoints; the primary endpoint is single and pre-declared, and every endpoint —
including null results — is reported.

## 7. Stop-loss lines (pre-written)

- **L1** If the P1 increment is ≤ 0 or its CI includes 0 → the manuscript keeps the triage-only
  positioning and the negative is reported.
- **L2** If p@10 for every model ranking is ≤ the carry-forward baseline's p@10 → the emergence claim is
  not upgraded under any wording.
- **L3** Fewer than 500 evaluable outcome sequences or fewer than 5 stratum-A hits → DEFER and report
  "not evaluable"; thresholds are not changed.
- **L4** No post-hoc change of window, thresholds, rankings or endpoints; any change requires
  pre-registration v3 with a written reason, and the v2 evaluation is still reported.
- **L5** Outcome window must not overlap the pre-registration batch.

## 8. Verdict table (outcome → allowed claim)

| if | then |
|---|---|
| P1 significant positive and S1 p@10 above the carry-forward baseline | the frozen ranking carries prospective information beyond prevalence — "the frozen ranking anticipated expansion of pre-2023 variants" |
| P1 null but S4/S5 positive at block level | "the frozen model discriminates among mutations first seen after 2022" — a scoring claim, explicitly **not** a prediction-of-appearance claim |
| P1 and S4 both null | report the negative; positioning stays functional triage |

## 9. Immutability

The payload hash is recorded in `MANIFEST.sha256`, the evaluator verifies it before every run, and a
mismatch aborts the evaluation. This file must not be edited after the outcome window opens; corrections
go into a dated addendum, and a changed prediction requires v3.

## 10. What this does not claim

Nothing here is a result. In particular: (i) no claim that the model will beat prevalence; (ii) no claim
about variant-level or sequence-level risk (G26 was negative; this test is mutation-level); (iii) no
claim that stratum B's endpoint is "prediction of a new mutation" — those mutations are already observed
in the pre-registration window, so the endpoint is *expansion*, and the boundary is the same one CoVFit
draws for itself; (iv) no claim of independence across mutations — the block structure is exactly the
reason CIs are block-based.

## 11. Evaluation procedure

```bash
# when the next GISAID export lands (build the manifest with the same pipeline as report 12):
python agent/prospective_leg/prereg_v2/evaluate_prereg_v2.py \
    --manifest <new_batch>/g16/batch_manifest.tsv --label primary \
    --outdir agent/prospective_leg/prereg_v2/eval
```

Outputs `eval/evaluation_primary.json` and `.md` with the full endpoint table, every endpoint
regardless of sign. The evaluator also supports `--label rehearsal` (reproduce the published first-pass
numbers on the pre-registration window) and `--label rehearsal_split` (two disjoint observed
sub-windows) — both are acceptance tests of the evaluator itself, not evidence about the model.

## 12. Audit notes recorded at freeze time

1. **Two score sources, one model.** `dapt_pllr` for stratum A comes from
   `fitness_forecast_merged.tsv`; for stratum B from `g16/scores.tsv`. On the 158 mutations scored by
   both, the values differ by up to 0.156 (quantisation at 1/32 steps) with Spearman 0.9993 — a
   batching/quantisation artefact, negligible for ranking, but recorded rather than hidden. Each
   stratum is ranked within its own consistent source.
2. **Candidate ceiling.** Stratum A is frozen at the 2022 observable universe; in the first pass 59.4%
   of window mutation-sequence pairs involved mutations outside it. Stratum B exists precisely to
   measure the part of the space that stratum A cannot see.
3. **One window, one export.** A single outcome window (and, for the pre-registration batch, the ~10k
   Augur-package cap) bounds what can be concluded; baseline frequencies are therefore estimates, and
   the protocol's minimum-data rule is what protects the analysis from an underpowered window.
4. **Feasibility of the horizon.** The first-pass batch spans 2024-09 → 2026-09 (14 months, 8,949
   sequences; 3,145 in the prospective window). The outcome window is ~6.5 months; stop-loss L3 is the
   pre-committed response if the next export is thinner.
