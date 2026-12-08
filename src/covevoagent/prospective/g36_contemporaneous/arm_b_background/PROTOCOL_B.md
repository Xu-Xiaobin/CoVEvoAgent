# G36 arm B — background-aware reference frame (contemporaneous universe, 2025 origin → 2026 outcome)

**Frozen before any background score was computed.** Arm B asks whether §31's negative verdict is an
artefact of the reference frame: every score in G36 is computed on the **ancestral (Wuhan-Hu-1) RBD**,
while the substitutions it ranks circulated on a background that had already diverged from Wuhan at
**24 positions** of the 223-residue window. G34 established that this mismatch is a real, localisable
error mechanism (on re-anchored candidates, 2022-06 moved ρ −0.393 → +0.105), so the cheapest
remaining way to attack the G36 conclusion is to move the reference frame and re-run the identical
endpoint.

## 1. Question

With the substitution placed on the **W1-dominant RBD background** instead of Wuhan, does the frozen
DAPT PLLR ranking acquire an increment over carry-forward prevalence that it did not have in §31?

**Rung 3** (the outcome window already exists) — identical to G36, and this arm inherits every G36
boundary. It is a **paired** comparison: same 952-mutation universe, same rare cohort, same outcome,
same blocks, same bootstrap — only the residue context of the scoring input changes.

## 2. Inputs

| role | file |
|---|---|
| manifest (sequences, dates, RBD strings, substitutions) | `agent/prospective_leg/full_export/g16/batch_manifest.tsv` |
| ancestral scores + universe | `../g36_universe.json` (built by `../build_g36.py`) |
| frozen scoring assets | ESM2-650M `esm2_t33_650M_UR50D` + DAPT LoRA adapter `output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter` (the G34 A1 / G16 deployed assets) |
| scorer | `src.dms_scoring.score_single_mutation_pllr` (masked-marginal PLLR, arbitrary background) |

## 3. Background rule (fixed here, before scoring)

**Background = the modal RBD haplotype over the sequences collected 2025-10-01 → 2025-12-31** (the
three months ending at origin T = 2025-12-31), computed on the **common 222-residue frame**
(positions **319–540**), ties broken by the lexicographically smallest string. Two deviations from
G34's rule, both forced and stated in advance:

1. **Source.** G34 read the background from the G26 monthly haplotype table, whose `months_covered`
   is `2010-12 … 2025-07` — it cannot supply a background for a 2025-12-31 origin. Arm B therefore
   computes the modal haplotype from the same manifest that defines the universe, windows and
   outcomes, which keeps one pipeline and one coordinate frame.
2. **Frame.** In this manifest 90.8% of rows carry a **222**-residue RBD string (the window's final
   residue is absent) and 9.2% carry 223; measured before scoring, the label convention is exact on
   both: for every checked token `X{p}Y`, `rbd_sequence[p − 319]` is the **mutant** residue
   (`3999/4000` rows consistent in a 4,000-row check, the single failure being an X-containing row;
   late positions ≥ 500 are consistent 137,460/137,460). Arm B therefore uses the 222-residue frame
   (positions 319–540) and **excludes any universe position ≥ 541**, which is reported rather than
   silently dropped. Because the slice is reference-coordinate, **no re-anchoring is needed** (unlike
   G34, which had to repair G26's naively windowed strings).

## 4. Scoring

`score_single_mutation_pllr(model=DAPT adapter, sequence=background with the mutant residue placed at
index pos−319)` for every universe mutation, plus the same for the raw ESM2 backbone as a control
(`--models both`). A pair is **skipped** if the background already carries the mutant residue at that
position (the substitution is not a substitution on that background); the skip count is reported, and
**if skips exceed 20% of the universe the arm is declared not comparable to §31** (stop-loss LB3)
rather than silently analysed on a shrunken set.

## 5. Endpoints (identical to §31 except for the ranking)

- **Primary PB1** = rare cohort: `Spearman(bg_dapt_pllr, W2 frequency) − Spearman(carry-forward, W2 frequency)`,
  block bootstrap over the same φ ≥ 0.9 blocks, B = 2,000, seed 20260914.
- Secondary: the same increment for `bg_raw_pllr`; **paired** contrast `ρ_bg − ρ_ancestral` (same
  mutations) with the same bootstrap; p@10/20/50 on the hit outcome (≥1%) for `bg_dapt_pllr` versus
  `dapt_pllr` versus carry-forward; the **re-anchored subset** contrast (positions where the
  background differs from Wuhan), which is the mechanism G34 identified; the universe stratum
  (all 952) and the already-common stratum; the secondary origin T′ = 2025-09-30 (its own three-month
  background = 2025-07-01 → 2025-09-30); and the gain outcome.

## 6. Pre-declared expectation (recorded before scoring, from the earlier discussion)

The **sign stays negative** and the gap narrows: point forecast **PB1 ∈ [−0.25, −0.10]** against the
ancestral **−0.3685**, with the largest movement on the re-anchored subset. Rationale: G34 already
showed that background-awareness improves the score's *mechanism* without making it predictive
(2022-12: background −0.143 versus growth +0.178), and it never beat the prevalence/growth baselines.

**Verdict rules, fixed now.** If PB1 > 0 with a CI excluding 0 → the ancestral reference frame was the
binding obstacle, §31's conclusion must be revised, and the claim that "the frozen ranking adds
information beyond prevalence on a contemporaneous universe" becomes available. If PB1 ≤ 0 or its CI
includes 0 → the §31 verdict does not depend on the reference frame, and that is recorded as a
strengthening, not a null.

## 7. Stop-losses

- **LB1** PB1 ≤ 0 or CI includes 0 → no claim change; the negative stands and is recorded as
  reference-frame-robust.
- **LB2** If the re-anchored-subset contrast fails to improve on the ancestral score, the G34
  mechanism **did not transfer to the 2025 era** and that failure is the finding (it would be the
  first era where the mechanism does not appear).
- **LB3** Skips > 20% of the universe → arm declared not comparable; report the skip structure.
- **LB4** No post-hoc change of background rule, cohort, endpoints or thresholds.

## 8. Boundaries inherited and new

Rung 3; single modal background per origin (no per-lineage stratification); the v3 heads keep their
2022-era targets, so this arm moves only the PLLR channel; the modal haplotype is a coarse summary of
a 691-haplotype background distribution (modal share 13.3%); the outcome is expansion, never first
appearance; anything the model could score on this background is still scored by frozen 2022-era
weights.
