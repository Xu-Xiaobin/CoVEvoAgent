# user_cut_w1_2024_2025 — the user's exact walk-forward cut (2026-09-16, log Phase 173 / report §37)

Answers the pending item recorded in `report §34.8` / `goal §8`: *how strong is a **one-year-stale**
persistence baseline?* The proposal was to treat **2025-09 as "now"**, observe only 2024-09 → 2025-09
and validate on 2025-09 → 2026-09. The design is the one the project runs (G36/§29); this is its exact
cut, and the quantity that had never been measured is the baseline's ρ.

- `cut_metrics.py` — analysis: candidate scores read from the frozen G11 table (nothing re-fitted),
  outcome = W2 frequency in the corrected-label manifest, four baselines on the same outcome,
  Spearman/p@k/AUC, expansion enrichment with a hypergeometric tail, and a paired block bootstrap of
  Δρ (698 frozen φ ≥ 0.9 clusters, B = 2,000, seed 20260916). **Self-check:** re-runs the published
  full window and compares against the corrected reference; the run reports PASS or the exact
  disagreements.
- `user_cut_metrics.json` — every number, plus both windows' recomputations (`reference_full_window`,
  `user_cut`), per-ranker top-10 lists, hit decomposition and diagnostics.
- `REPORT.md` — method, results, verdict and the five stated caveats.

```bash
conda run -n esm_rbd_dapt python cut_metrics.py     # ~30 s, CPU only, no GPU, no new data
```

Headline: with W2 = 2025-09 → 2026-09 (95,492 sequences, 552 candidates, 53 hits, base 9.60%), the
frozen DAPT-PLLR ranking scores ρ **0.2916** / p@10 0.60 while a **one-year-stale** carry-forward
scores ρ **0.5918** / p@10 1.00 (Δρ = −0.2967 [−0.3977, −0.1904], P(Δρ ≤ 0) = 1.000). The model wins
only against the 3.5-year-old training-era snapshot (+0.1752) and is the only ranker that finds any
of the 23 *expansions* (2 in its top-10 = 4.8× the 4.17% base, p = 0.061) — functional triage, not
forecasting. Inputs are the corrected-label manifest and the G11 weekly frequency series; bulk
`*.tsv` inputs are gitignored and regenerable per `../corrected_run/README.md`.
