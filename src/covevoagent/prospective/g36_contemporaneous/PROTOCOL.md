# G36 — Contemporaneous-universe replay (rung 3): 2025 origin → 2026 outcome

**Frozen before any outcome was computed.** This file fixes the windows, the cohort, the rankings,
the baselines, the endpoints, the statistics and the stop-loss lines of the experiment that removes
the one objection the prospective leg (§12/§19/§29) could not remove: a candidate universe frozen at
2022-12 cannot contain the mutations that dominated 2024-2026 (59.4% of window mutation-sequence
pairs were outside it in the first pass; 716/1,057 mutations at full depth). Here the universe is
defined by **observations inside the era itself**, so every 2026 riser that already existed in 2025
is in-universe by construction, and the question becomes the one a surveillance team actually asks:
*among substitutions already circulating, which ones expand?*

## 1. Question and evidence rung

**Question.** At origin T = 2025-12-31, does the frozen ranking (`dapt_pllr`, DAPT adapter + ESM2-650M
masked-marginal PLLR; plus the v3 heads and raw ESM2) carry information about which already-circulating
RBD substitutions rise in frequency during 2026 — **beyond carry-forward prevalence**?

**Rung.** 3 of the report §17.4 ladder (replay with reconstructed availability). The outcome window was
already observed when this protocol was written, so this is **not** a pre-registered prospective test
and must never be reported as one (G27 remains the only rung-4 item, and its primary evaluation is
still data-blocked). What this design does carry is pre-declared discipline on a replay: windows,
cohort, endpoints, statistics and stop-losses are fixed in this file before the outcome frequencies
are computed, and every endpoint is reported regardless of sign.

## 2. Inputs (all frozen; hashes in `MANIFEST.sha256`)

| role | file |
|---|---|
| sequences + per-sequence RBD substitutions | `agent/prospective_leg/full_export/g16/batch_manifest.tsv` (131,381 QC-passed RBD-usable sequences, collection 2025-07-10 → 2026-09-01) |
| frozen scores | `agent/prospective_leg/full_export/g16/scores.tsv` (1,057 mutations: `raw_pllr`, `dapt_pllr`, `v3_ACE2_binding`, `v3_RBD_expression`, `v3_LY_CoV1404_escape`) |
| availability (submission lag) | `agent/prospective_leg/g29_frequency_forecast/availability_counts.pkl` — `(collection_week, lag_week, lineage_id) -> n`, 872,956 keys |
| composite z-references | `agent/prospective_leg/prereg_v2/frozen_predictions_v2.json` → `z_references` (mean/std ddof=0 over the G11 552 cohort) |

No new scoring, no training, no threshold tuning: the scores are the same frozen assets the deployed
G16 loop imports, and every mutation in both windows is already scored (952/952 and 579/579 covered).

## 3. Windows (disjoint by construction)

| window | definition | sequences | mutations observed |
|---|---|---|---|
| **W1 (construction)** | collection 2025-07-10 → 2025-12-31 | 94,898 | 952 |
| **W2 (outcome, primary)** | collection 2026-01-01 → 2026-07-31 | 34,765 | — |
| W2 (outcome, sensitivity) | collection 2026-01-01 → 2026-09-01 | 36,483 | 579 |
| W1′ / W2′ (secondary origin) | origin T′ = 2025-09-30: W1′ = 2025-07-10 → 2025-09-30 (60,403), W2′ = 2025-10-01 → 2026-07-31 | | |

The primary outcome window stops at **2026-07-31** so that the export snapshot (downloaded
2026-09-13/14) leaves ~6 weeks of submission slack; the full window is the pre-declared sensitivity.
W1 and W2 do not overlap (L5).

## 4. Availability reconstruction (expected visibility)

For a sequence collected in week `c`, weight `w = P(lag ≤ wk(T) − c | c)`, the week-marginal survival
of the submission lag measured over 18,495,667 GISAID metadata rows (G29). Sequences in a collection
week with no lag data get `w = 0`; the final week before T is therefore effectively invisible, which is
the point (a real-time system on 2025-12-31 had not seen it). Every W1 frequency is **weighted**:
`freq_W1(m) = Σ_{s∋m} w_s / Σ_s w_s`, and weekly frequencies use the same weights.

**Declared limitation.** The lag table's lineage vocabulary comes from the GISAID metadata `Lineage`
column while the manifest's comes from Nextclade, and the two do not share keys (only 39/94,898
sequences matched a `(week, lineage)` cell), so the lineage-conditional refinement is unavailable and
the week-marginal is used. The **unweighted** (collection-date-only) variant is reported as a
sensitivity; §21/G29 measured that convention as inflating model skill by +0.175 ρ, so the weighted
form is the stricter and is primary.

## 5. Cohort

- **Universe stratum (n = 952)** — every substitution observed in W1, scored by the frozen assets.
- **Rare cohort (primary)** — universe members whose weighted W1 frequency is **< 1%** (the G11/G26/G28
  rare rule): the "will it expand?" question.
- Everything is analysed **stratified**: the cohort and the universe are never pooled.

## 6. Outcomes (fixed)

- **hit** = W2 frequency ≥ 1% (primary binary outcome).
- **gain** = (max weekly W2 frequency) − (max weekly W1 frequency) — the G11 outcome rule.
- **W2 frequency** (continuous) for rank correlations.

## 7. Rankings and baselines

| role | definition |
|---|---|
| **primary ranking** | `dapt_pllr` |
| secondary rankings | `v3_fitness_z` = z(ACE2)+z(expr); `v3_composite_z` = z(ACE2)+z(expr)+z(escape); `raw_pllr`; z from the frozen G27 references |
| **primary baseline** | carry-forward = weighted W1 frequency |
| secondary baselines | growth = logit slope of weighted weekly frequency over the last 8 weeks of W1, clamped to ±1.5 logit; W1 max weekly frequency; train-era (2022-12) frequency where defined |

Ranking rule: descending score, ties broken by mutation name ascending.

## 8. Statistics

Block bootstrap over φ ≥ 0.9 co-occurrence blocks (union-find over the W1 binary presence matrix, the
G27 rule), B = 2,000, seed 20260914, 95% percentile CI. **Primary endpoint P1′** = on the rare cohort,
`Spearman(dapt_pllr, W2 frequency) − Spearman(carry-forward, W2 frequency)`, with the increment
recomputed in every resample. Secondary: p@10/20/50 on the hit outcome, stratified outcomes
(appearance ≥ 1 sequence / ≥ 1% / ≥ 10% / monthly dominance ≥ 0.50), the same endpoints for every
secondary ranking and baseline, the secondary origin T′, and the unweighted sensitivity. No
multiplicity correction across secondaries; the primary endpoint is single and declared here.

## 9. Design diagnostic (must be reported first)

**Ceiling diagnostic**: share of W2 risers (mutations reaching ≥ 1% in W2) that were already observed
in W1. This number is what the experiment exists to move: in the 2022-frozen design it was structurally
low (the universe could not contain them).

## 10. Stop-loss lines (pre-written)

- **L1** P1′ ≤ 0 or its CI includes 0 → the model adds nothing to carry-forward prevalence on this
  design; keep the triage-only positioning and report the negative.
- **L2** If p@10 of every model ranking is ≤ the carry-forward baseline's p@10 → the emergence claim is
  not upgraded under any wording.
- **L3** If **fewer than 50%** of W2 risers were already observed in W1, the design fails its own
  purpose (the contemporaneous universe does not contain the risers) → report that as the finding and
  do not interpret the remaining endpoints as a test of the ceiling.
- **L4** No post-hoc change of window, cohort, thresholds, rankings or endpoints; any change requires a
  dated v2 protocol with a written reason, and this protocol's results are still reported.
- **L5** W1 and W2 must not overlap; the scripts assert this and abort on violation.

## 11. What this does not claim

- Not prospective: the outcome existed before the protocol was written (rung 3).
- Not a variant-level or sequence-level claim (G26 was negative; this is mutation-level).
- Not a claim about newly appearing mutations: every candidate is already observed in W1, so the
  endpoint is **expansion**, never first appearance.
- Not independent across mutations: CIs are block-based, and nominal n is never reported as
  independent evidence.

## 12. Procedure

```bash
python agent/prospective_leg/g36_contemporaneous/build_g36.py      # windows, weights, frequencies, blocks
python agent/prospective_leg/g36_contemporaneous/evaluate_g36.py   # endpoints, bootstrap, stop-losses
```
