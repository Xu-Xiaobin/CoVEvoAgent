# Prospective leg — 2026 GISAID batch vs the 2022-12 frozen models

- Batch (QC-passed, RBD-usable): **131,381** sequences; prospective window (≥2025-07-10) **131,381** sequences.

- Candidate universe: the G11 train-era cohort (**552** single mutations observed up to 2022-12, scored by the frozen models — zero leakage).

- Outcome: window frequency ≥ 1% → **53 hits** (base rate 9.6%).


## Top-k precision (fraction of top-k that actually rose ≥1%)

| ranking | p@10 | p@20 | p@50 | p@100 | Spearman vs window freq |
|---|---:|---:|---:|---:|---:|
| pred_fitness_plus_escape | 0.30 | 0.30 | 0.20 | 0.20 | 0.170 |
| pred_fitness | 0.30 | 0.30 | 0.22 | 0.16 | 0.117 |
| dapt_pllr | 0.60 | 0.35 | 0.22 | 0.20 | 0.287 |
| baseline_last_train_freq | 0.90 | 0.90 | 0.64 | 0.33 | 0.108 |
| baseline_train_max_freq | 0.50 | 0.35 | 0.40 | 0.26 | 0.259 |

## What the rankings flag (top-10)

**pred_fitness_plus_escape**: K444M(0.0%), K444Q(0.0%), V445A(2.9%✓), K444E(0.0%), V445F(0.0%), L452Q(0.0%), V445H(20.1%✓), T478K(70.0%✓), N439K(0.0%), L455M(0.0%)

**dapt_pllr**: N501Y(99.4%✓), E484K(96.1%✓), S477N(99.7%✓), L452R(3.9%✓), N439K(0.0%), T478K(70.0%✓), N440K(96.4%✓), N501T(0.0%), S494P(0.0%), A520S(0.0%)

**baseline_last_train_freq**: N501Y(99.4%✓), Y505H(96.3%✓), Q498R(99.3%✓), S477N(99.7%✓), D405N(99.9%✓), S373P(99.9%✓), S375F(99.8%✓), S371F(99.7%✓), T376A(95.5%✓), E484A(0.0%)


## Novelty (mutations absent from the 2022 candidate universe)

- observed window mutations: 554; not in cohort: **238**

- mutation-sequence pairs: cohort 3,846,743 vs novel 90,004 (2.3% novel)

- top novel: V445R (64%), I326V (3%), N532S (0%), N532K (0%), N532D (0%), V483S (0%), T323I (0%), N481R (0%), T478L (0%), V445Q (0%)


## Dominant window mutations that ARE in the cohort (model percentile)

| mutation | window freq | first month | pct(v3 composite) | pct(DAPT PLLR) | pct(prevalence) |
|---|---:|---|---:|---:|---:|
| S373P | 99.9% | 2025-07 | 0.48 | 0.83 | 0.99 |
| D405N | 99.9% | 2025-07 | 0.44 | 0.85 | 0.99 |
| S375F | 99.8% | 2025-07 | 0.62 | 0.62 | 0.99 |
| N460K | 99.7% | 2025-07 | 0.87 | 0.61 | 0.97 |
| R408S | 99.7% | 2025-07 | 0.05 | 0.73 | 0.98 |
| S371F | 99.7% | 2025-07 | 0.75 | 0.86 | 0.99 |
| S477N | 99.7% | 2025-07 | 0.90 | 1.00 | 0.99 |
| K356T | 99.6% | 2025-07 | 0.14 | 0.75 | 0.95 |
| N501Y | 99.4% | 2025-07 | 0.86 | 1.00 | 1.00 |
| Q498R | 99.3% | 2025-07 | 0.02 | 0.80 | 1.00 |
| K417N | 97.2% | 2025-07 | 0.32 | 0.98 | 0.98 |
| I332V | 97.0% | 2025-07 | 0.74 | 0.40 | 0.94 |
