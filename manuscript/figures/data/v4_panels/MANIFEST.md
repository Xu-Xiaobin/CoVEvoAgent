# v4 panel data — manifest

Small, re-derivable CSV files for the illustrator. One CSV per figure panel; every CSV starts with
`#` comment lines naming the exact source file(s) and the JSON key paths / column names used, so any
cell can be re-derived by hand. All values were read from artifacts with Python (`build_panels.py`,
next to this file, rebuilds every CSV; `NA` = cell not applicable, never a substitute for a number).

Produced 2026-09-18. Additive only: nothing outside `report/figure_draw_v2/` was modified.

## Files

| file | panel | rows | source artifact(s) | verification status |
|---|---|---:|---|---|
| `fig1f_trust_audit.csv` | Fig 1f — trustworthiness (lockbox / rolling origin / conformal) | 26 | `…/reviewer_response/r3a_lockbox/single/model/eval_lockbox_once/eval_dms_sft_v3.json`; `…/r3a_lockbox/panel/model/eval_lockbox_once/eval_dms_sft_v3.json`; `…/r9b_conformal_calibration.json`; `…/r9a_replay_{20210630,20211231,20220630}/emergence_replay.json` | verified from artifact (25 values read; mean/min/max are means over artifact values) |
| `fig2a_emergence_origins.csv` | Fig 2a — four-origin emergence replay | 4 | `…/r9a_replay_{20210630,20211231,20220630}/emergence_replay.json`; `…/r9a_replay_validation_2022-12-31.json`; cross-check `…/r5_epi_baselines.json` | verified from artifact — matches every expected value (model +0.057/+0.005/+0.025/+0.152; growth 0.551/0.489/0.533/0.406) |
| `fig2e_persistence_decay.csv` | Fig 2e — persistence decay vs staleness (NEW) | 3 | `agent/prospective_leg/user_cut_w1_2024_2025/user_cut_metrics.json`; `n_blocks` from `agent/prospective_leg/prereg_v3/frozen_predictions_v3.json`; prose in `report/report.md` §37 | verified from artifact (two artifacts; `n_blocks` is a second-file lookup — see Open items 3) |
| `fig4d_sign_boundary.csv` | Fig 4d — two-sided sign boundary | 73 | `esm_ft/esm_rbd_dapt/output/other_virus/zero_shot_eval.json`; `…/reviewer_response/r10a_other_virus_ci.json`; `benchmark/results/g20_threestage/g20_threestage_report.json`; **report text** for one SARS-CoV-2 row | partially verified — 66 per-target/group rows + 2 SARS-CoV-2 rows verified from artifacts; 1 row report-text only (Open items 1); rabies polarity disagreed with the report (Open items 2) |
| `fig5e_delivery_audit.csv` | Fig 5e — delivery audit (NEW) | 6 | `Agent/output/real_v2/{results.json,summary.md,paper_table.md}`; `Agent/output/real_v1/results.json` (pre-fix) | verified from artifact (`real_v2` CIs reproduce `paper_table.md` exactly); `real_v1` CIs derived from artifact counts with the run's own `Agent/analyze_run.py::wilson()` — no artifact prints them (Open items 5) |
| `fig2f_jn1_block_rank.csv` | Fig 2f — JN.1/KP.3 block rank, corrected labels | 2 | `agent/prospective_leg/corrected_run/scripts/g28_future_genotype.{json,py}`; `…/corrected_run/g16/{batch_manifest,scores}.tsv`; cohort membership from `esm_ft/…/output/fitness_forecast/fitness_forecast_merged.tsv` | verified from artifact — recomputed with the g28 script's own set/block definitions; the method reproduces the superseded 7–87/89 claim on the old labels (Open items 6) |

Row counts: 26 + 4 + 3 + 73 + 6 + 2 = **114 data rows** (plus headers). No cell in any file is
`MISSING`: every value asked for was found in an artifact except the one flagged in Open items 1,
which is carried as a documented report-text row rather than invented.

## Open items

1. **Fig 4d, SARS-CoV-2 left panel: the expected ρ = −0.17 is not a monoclonal-escape number.**
   The figure spec (`report/paper_figures_spec_v4.md` §4d) puts "DAPT site PLLR vs monoclonal escape,
   ρ = −0.17" in the left panel and cites "report.md §6 and the Fig 2a note". The number is real but it
   belongs to a different axis: `report/report.md` §11.10 (2022-12-31 row, and §6.4) gives DAPT PLLR
   **−0.174 against frequency gain (emergence)**, not against monoclonal escape. No artifact in the
   repository pairs DAPT PLLR with the LY-CoV1404 escape labels at ρ ≈ −0.17; the artifact value for
   that pairing is **−0.0558** pooled (`benchmark/results/g20_threestage/g20_threestage_report.json`,
   §5.1 table) with per-target ≈0 (+0.0061 / +0.0423 / −0.0704). Both quantities are in the CSV, the
   −0.174 row labelled as report-text only. **Decision needed:** draw −0.056 (escape axis, artifact) or
   −0.17 (emergence axis, report text) — they must not be labelled as the same quantity.
2. **Fig 4d, rabies polarity disagrees with the report.** `report/report.md` §11.8 and
   `report/other_virus_zero_shot.md` say rabies is **7/8 targets positive**; the artifact
   (`zero_shot_eval.json` `rabies.per_target`) has **6/8 positive** (CR57 −0.0033, CTB012 −0.0276), and
   `r10a_other_virus_ci.json` independently reports `n_positive_targets: 6`. The mean (+0.0545) is not
   affected. The report text is wrong; the CSV follows the artifact.
3. **Fig 2e, block count.** The requested `n_blocks` = **698** is the number of frozen φ ≥ 0.9 clusters
   (`prereg_v3/frozen_predictions_v3.json` → `blocks.n_blocks`); the paired bootstrap in
   `user_cut_metrics.json` actually resamples the **528** clusters that carry candidates
   (`…block_bootstrap_delta_rho_model_minus_baseline.n_clusters = 528`, B = 2000, seed 20260916). Both are
   recorded; 698 is in the column, 528 is in the header comment.
4. **Fig 2e, model ρ.** Every row is the "now = 2025-09" cut, so `model_rho` is constant at **0.2916**.
   The **0.2867** full-published-window value is a different window and lives only in the artifact's
   self-check block (`user_cut_metrics.json` → `reference_full_window.rankings.dapt_pllr.spearman_vs_window_freq`);
   it is not a panel row.
5. **Fig 5e, `real_v1` confidence intervals.** `paper_table.md` prints CIs only for `real_v2`. The
   `real_v1` intervals in the CSV were computed from `real_v1/results.json` counts with the run's own
   `Agent/analyze_run.py::wilson()` (z = 1.96) — the same function that reproduces `real_v2`'s published
   intervals exactly (1.1% [0.5–2.6], 0.0% [0.0–1.2], 0.2% [0.0–1.3]). Nothing is guessed, but no
   artifact prints those three numbers.
6. **Fig 2f — the corrected annotation has no novel-stratum analogue.** The per-mutation data was present
   (corrected manifest + `scores.tsv`), so the recomputation was done; the result changes the annotation's
   meaning. Under corrected labels the JN.1/KP.3 block is **6 mutations** (F456L, G339H, I332V, L455S,
   N450D, Y505H; mean window frequency 0.9688) and **all six are cohort-observed**, so the block has
   **zero members in the decisive 27-mutation novel stratum** (`block_size = 0`, ranks `NA`). The only
   populated corrected row is the 121-mutation `window_all` stratum, where the six rank **18th–113th**
   (N450D 18, L455S 74, I332V 79, Y505H 81, F456L 83, G339H 113). The old "7th–87th of 89" is kept only
   as a clearly-marked superseded comment line; it came from the label-defect artefact set. Also note the
   corrected artifact stores only aggregates plus the top-4 block examples, so the per-member ranks in the
   CSV come from recomputing the script's own definitions, not from a stored per-mutation table.
7. **Interpretation note (Fig 1f).** The single-antibody lockbox expectation 0.259/0.237/0.312 is the
   **escape** row (`by_assay_target["LY_CoV1404_escape|<background>"]`). The same file's binding and
   expression within-target values (0.450–0.688) are supplied as the parallel rows so the panel can show
   all three assays; no other binding/expression headline exists in that artifact.
8. **Fig 1f rolling origin.** The "functional leg" uses `pred_fitness_plus_escape`, which equals
   `pred_fitness` at these three origins (those models have no escape head, `escape_in_head = false`);
   the CSV states this in the per-row `source_key`.

## Resolutions (2026-09-18, applied upstream)

Open item 1 (**decision needed**) is decided and is now **fully artifact-backed**: the Fig 4d left panel draws the
escape-axis value **−0.0558** from `benchmark/results/g20_threestage/g20_threestage_report.json`
(`pooled.dapt_pllr.spearman`; n = 778, p = 0.1199 — near-null and not significant), and the spec, the drafts and the
review all carry the warning that −0.17 / −0.174 belongs to the emergence (frequency-gain) endpoint and must not be
reused here. The one remaining report-text-only row is retained as a clearly marked cross-reference, not as a drawn value.
Open items 2 (rabies 6/8, sign test p = 0.29) and 3 (bootstrap resamples **528** candidate-carrying
clusters, not 698) were corrected in `report/report.md` / `report_zh.md`, `report/other_virus_zero_shot*.md`,
the drafts, the figure spec, `goal.md`, `log.md`, `reviewer_response*.md` and `paper_self_review.md`.
Open item 6 is now the *intended* annotation: the block has **0 of 27** members in the decisive novel
stratum and ranks 18–113 of 121 in the full window.
Open items 4, 5, 7 and 8 are documentation notes and need no action from the illustrator.

## Second audit pass (2026-09-18)

A second, independent audit (`docs/paper_number_audit_v0.4.md`) re-traced the drafts and flagged 16 items;
five touch panels. Resolutions applied to the spec (new caveat §9-17), the drafts and this package:

- **Fig 5e**: 99.8% trace / 1-of-416 unbacked is the **eight-tool** measurement; the **eleven-tool** A/B is
  **0.9922** with **3 of 397** unbacked (`Agent/output/toolset_ab_real4/toolset_ab.json`). Draw both arms.
- **Fig 2a/2e**: unchanged; the R8 window-frequency values belong to a different panel (S9/R8 text) and were corrected there.
- **Fig 5a**: only three of the four JN.1 mutations cross 0.1% on 2023-10-09; N450D crossed 2020-08-17.
- **Fig 5c**: quote ≈11–14× against a 0.37–0.48% baseline.
- **Fig 3f / Fig 4d / Fig 5e**: the serology zero-model fraction is 8% on the merged panel and 47% on the human panel.
