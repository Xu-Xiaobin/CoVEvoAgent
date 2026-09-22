# G27 pre-registration v2 - evaluation (rehearsal)

- payload hash verified: **True**
- outcome window: 2025-07-10 .. 2026-09-01 (131381 sequences)
- evaluable (>= 500 sequences): **True**

## stratum_a_cohort (n=552, blocks=529)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.269921 | 0.6 | 0.35 | 0.22 |
| v3_composite | 0.103493 | 0.3 | 0.3 | 0.2 |
| v3_fitness | 0.059821 | 0.3 | 0.3 | 0.22 |
| baseline_last_train_freq | 0.121876 | 0.9 | 0.9 | 0.64 |
| baseline_train_max_freq | 0.218468 | 0.5 | 0.35 | 0.4 |
| baseline_prereg_window_freq | 0.660504 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 341 | 0.617754 |
| ge_0.01 | 59 | 0.106884 |
| ge_0.1 | 34 | 0.061594 |
| dominance_maxmonthly | 35 | 0.063406 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.269921, "rho_baseline": 0.660504, "delta_point": -0.390583, "delta_block_bootstrap_mean": -0.38655, "delta_ci95": [-0.496984, -0.273867], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

## stratum_b_novel (n=89, blocks=37)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | -0.030334 | 0.4 | 0.35 | 0.52 |
| v3_composite | 0.061612 | 0.8 | 0.7 | 0.54 |
| baseline_prereg_window_freq | 0.957272 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 86 | 0.966292 |
| ge_0.01 | 52 | 0.58427 |
| ge_0.1 | 49 | 0.550562 |
| dominance_maxmonthly | 49 | 0.550562 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": -0.030334, "rho_baseline": 0.957272, "delta_point": -0.987606, "delta_block_bootstrap_mean": -0.827646, "delta_ci95": [-1.205904, -0.096117], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

**S4 (stratum B block level):** {"n_blocks": 37, "spearman_block_mean_dapt_vs_outcome": -0.029171, "spearman_block_mean_carryforward_vs_outcome": 0.883603, "increment": -0.912774, "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)"}

## Acceptance comparison against the published first pass

- matching metrics: **16/23**

| metric | evaluator | published | match |
|---|---:|---:|---|
| n_window_sequences | 131381 | 3145 | MISMATCH |
| n_candidates | 552 | 552 | OK |
| base_rate | 0.106884 | 0.105072 | MISMATCH |
| dapt_pllr.spearman | 0.269921 | 0.208574 | MISMATCH |
| dapt_pllr.p@10 | 0.6 | 0.6 | OK |
| dapt_pllr.p@20 | 0.35 | 0.35 | OK |
| dapt_pllr.p@50 | 0.22 | 0.22 | OK |
| v3_composite.spearman | 0.103493 | 0.121001 | MISMATCH |
| v3_composite.p@10 | 0.3 | 0.3 | OK |
| v3_composite.p@20 | 0.3 | 0.3 | OK |
| v3_composite.p@50 | 0.2 | 0.2 | OK |
| v3_fitness.spearman | 0.059821 | 0.084058 | MISMATCH |
| v3_fitness.p@10 | 0.3 | 0.3 | OK |
| v3_fitness.p@20 | 0.3 | 0.3 | OK |
| v3_fitness.p@50 | 0.22 | 0.22 | OK |
| baseline_last_train_freq.spearman | 0.121876 | 0.20165 | MISMATCH |
| baseline_last_train_freq.p@10 | 0.9 | 0.9 | OK |
| baseline_last_train_freq.p@20 | 0.9 | 0.9 | OK |
| baseline_last_train_freq.p@50 | 0.64 | 0.64 | OK |
| baseline_train_max_freq.spearman | 0.218468 | 0.210009 | MISMATCH |
| baseline_train_max_freq.p@10 | 0.5 | 0.5 | OK |
| baseline_train_max_freq.p@20 | 0.35 | 0.35 | OK |
| baseline_train_max_freq.p@50 | 0.4 | 0.4 | OK |
