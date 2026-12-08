# Prospective leg — 2026 GISAID batch vs the 2022-12 frozen models

- Batch (QC-passed, RBD-usable): **131,381** sequences; prospective window (≥2025-07-10) **131,381** sequences.

- Candidate universe: the G11 train-era cohort (**552** single mutations observed up to 2022-12, scored by the frozen models — zero leakage).

- Outcome: window frequency ≥ 1% → **59 hits** (base rate 10.7%).


## Top-k precision (fraction of top-k that actually rose ≥1%)

| ranking | p@10 | p@20 | p@50 | p@100 | Spearman vs window freq |
|---|---:|---:|---:|---:|---:|
| pred_fitness_plus_escape | 0.30 | 0.30 | 0.20 | 0.20 | 0.103 |
| pred_fitness | 0.30 | 0.30 | 0.22 | 0.16 | 0.060 |
| dapt_pllr | 0.60 | 0.35 | 0.22 | 0.22 | 0.270 |
| baseline_last_train_freq | 0.90 | 0.90 | 0.64 | 0.35 | 0.122 |
| baseline_train_max_freq | 0.50 | 0.35 | 0.40 | 0.26 | 0.218 |

## What the rankings flag (top-10)

**pred_fitness_plus_escape**: K444M(0.0%), K444Q(0.0%), V445A(2.9%✓), K444E(0.0%), V445F(0.0%), L452Q(0.0%), V445H(20.1%✓), T478K(70.0%✓), N439K(0.0%), L455M(0.0%)

**dapt_pllr**: N501Y(9.0%✓), E484K(6.4%✓), S477N(99.7%✓), L452R(3.9%✓), N439K(0.0%), T478K(70.0%✓), N440K(96.4%✓), N501T(0.0%), S494P(0.0%), A520S(0.0%)

**baseline_last_train_freq**: N501Y(9.0%✓), Y505H(6.1%✓), Q498R(9.0%✓), S477N(99.7%✓), D405N(99.9%✓), S373P(99.9%✓), S375F(99.8%✓), S371F(99.7%✓), T376A(95.5%✓), E484A(0.0%)


## Novelty (mutations absent from the 2022 candidate universe)

- observed window mutations: 1057; not in cohort: **716**

- mutation-sequence pairs: cohort 3,886,561 vs novel 5,689,970 (59.4% novel)

- top novel: N487C (91%), P491L (91%), C488Y (91%), S494Y (91%), Y489F (91%), Q493S (91%), V534K (91%), S530T (91%), N540F (91%), G526P (91%)


## Dominant window mutations that ARE in the cohort (model percentile)

| mutation | window freq | first month | pct(v3 composite) | pct(DAPT PLLR) | pct(prevalence) |
|---|---:|---|---:|---:|---:|
| S373P | 99.9% | 2025-07 | 0.48 | 0.83 | 0.99 |
| D405N | 99.9% | 2025-07 | 0.44 | 0.85 | 0.99 |
| S375F | 99.8% | 2025-07 | 0.62 | 0.62 | 0.99 |
| N460K | 99.7% | 2025-07 | 0.87 | 0.61 | 0.97 |
| R408S | 99.7% | 2025-07 | 0.05 | 0.73 | 0.98 |
| S371F | 99.7% | 2025-07 | 0.75 | 0.86 | 0.99 |
| S477N | 99.6% | 2025-07 | 0.90 | 1.00 | 0.99 |
| K356T | 99.6% | 2025-07 | 0.14 | 0.75 | 0.95 |
| K417N | 97.2% | 2025-07 | 0.32 | 0.98 | 0.98 |
| I332V | 97.0% | 2025-07 | 0.74 | 0.40 | 0.94 |
| G339H | 97.0% | 2025-07 | 0.91 | 0.03 | 0.97 |
| L455S | 96.7% | 2025-07 | 0.80 | 0.54 | 0.92 |
