# Amendment 2026-09-15 — window-side labelling defect; the decisive stratum is rebuilt as pre-registration v3

**Status:** dated addendum to the frozen v2 pre-registration, written **before** any outcome-window
sequence exists locally (the window opened 2026-09-12; the outcome data does not exist in this
repository and no primary evaluation has been run). `frozen_predictions_v2.json` is **not modified** —
its hash still matches `MANIFEST.sha256`, and its evaluation is still owed and will be reported.

## 1. What was found

`build_manifest_full.py` strips alignment gaps **before** indexing positions:

```python
rbd = rbd_aln.replace("-", "")
subs = [f"{ref_rbd[i]}{RBD_START + i}{aa}" for i, aa in enumerate(rbd) if aa != ref_rbd[i]]
```

Whenever a query carries a gap inside the 223-column RBD window the two coordinate systems diverge, and
**118,966 of 131,381 rows (90.5%)** do: the era's dominant RBD haplotype carries a one-residue gap at
reference position **483**. Evidence independent of the builder: re-inserting a single gap at the
window's optimum makes the modal haplotype differ from Wuhan-Hu-1 at **exactly 32 positions**, all
canonical (`I332V … N481K, `**`V483-`**`, E484K, F486P, N487D, Q493E, Q498R, N501Y, Y505H`); without it
the same string shows 79 differences and reads `S/G/Q` at 493/501/505 instead of `E/Y/H`. Full analysis:
`report §31.1`, `agent/prospective_leg/g36_contemporaneous/fix_del483/CORRECTION.md`.

**The same signature is present in the first-pass batch that defined v2** — the batch v2's candidate
universe was built from. 269 of its 389 distinct tokens were shifted or spurious; under the corrected
rebuild the same batch has **120** distinct tokens.

## 2. Why this reaches the decisive stratum

| quantity | v2 (superseded labels) | corrected |
|---|---:|---:|
| distinct tokens in the pre-registration batch | 389 | **120** |
| distinct tokens in the pre-registration window (full export) | 1,057 scored | **554** |
| stratum B (novel) members at positions ≥ 484 | **66 of 89 (74.2%)** | 0 — corrected positions are exact |
| stratum B (novel), v2 definition | **89** | 24 (first-pass corpus) / **238** (full-export corpus) |
| stratum B members that are not corrected tokens at all | **65 of 89 (73%)** | — |

Stratum B is the layer where this design makes its strongest claim (no prevalence competitor exists
there). Three quarters of it was an artefact of a labelling bug, so evaluating v2's B as written would
have measured the bug.

## 3. Decision

1. **v2 stays frozen and is still owed.** Its payload hash is unchanged; per protocol §9 and stop-loss
   L4 a changed prediction requires a new version, and the v2 evaluation must still be reported.
2. **v3 is frozen now** (`src/covevoagent/prospective/prereg_v3/`, payload `c9259980…` (original `41dd9703…`; path-only re-sign 2026-12-08)), containing:
   the same assets, the same windows (pre-registration 2025-07-10 → 2026-09-01; outcome 2026-09-12 →
   2027-03-31), the same endpoints (P1, S1–S6), the same statistics (block bootstrap B = 2,000,
   seed 20260914) and the same stop-losses L1–L5, with the window side rebuilt from corrected labels:
   **stratum A unchanged (552)**, **stratum B = 238** (corrected full-export corpus) plus a
   **first-pass continuity stratum of 24**, blocks recomputed (462 window blocks, 698 including
   singleton cohort members), z-references unchanged.
3. **Why freezing now is legitimate.** The outcome window's sequences do not exist yet — no export
   contains them (the local exports end 2026-09-01) and none has been scored. Nothing about the outcome
   informed this amendment; the change is confined to predictor-side labels.
4. **Both evaluations will be reported**, v2 on its frozen payload and v3 on this one, once the outcome
   data exists. If they disagree, that disagreement is the finding.

## 4. Acceptance evidence for v3 (recorded here so it cannot be retro-fitted)

- Tamper check passes: the evaluator recomputes the payload hash from the file and matches
  `MANIFEST_V3.sha256`.
- Rehearsal runs end-to-end on the corrected window manifest: 131,381 outcome sequences, A 552, B 238,
  published-comparison block 16/23 (the same seven differences a 42× larger batch must produce).
- `rehearsal_split` runs on the second half (36,483 sequences).
- Re-running the rehearsal reproduces the numbers exactly (identical modulo the run timestamp).
- Every corrected token in both strata has a frozen score; `missing_scores` is empty.

## 5. What this amendment does not do

It does not change the model, the windows, the endpoints, the thresholds or the stop-losses; it does
not touch v2's payload; and it makes no claim about performance. The v2 and v3 payloads assert nothing
about whether the model works — that is what the outcome window is for.
