# G27 pre-registration v2 - evaluation (rehearsal)

- payload hash verified: **True**
- outcome window: 2025-07-10 .. 2026-09-01 (3145 sequences)
- evaluable (>= 500 sequences): **True**

## stratum_a_cohort (n=552, blocks=529)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.208574 | 0.6 | 0.35 | 0.22 |
| v3_composite | 0.121001 | 0.3 | 0.3 | 0.2 |
| v3_fitness | 0.084058 | 0.3 | 0.3 | 0.22 |
| baseline_last_train_freq | 0.20165 | 0.9 | 0.9 | 0.64 |
| baseline_train_max_freq | 0.210009 | 0.5 | 0.35 | 0.4 |
| baseline_prereg_window_freq | 1.0 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 103 | 0.186594 |
| ge_0.01 | 58 | 0.105072 |
| ge_0.1 | 34 | 0.061594 |
| dominance_maxmonthly | 38 | 0.068841 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.208574, "rho_baseline": 1.0, "delta_point": -0.791426, "delta_block_bootstrap_mean": -0.791841, "delta_ci95": [-0.86874, -0.71539], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

## stratum_b_novel (n=89, blocks=37)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | -0.110278 | 0.4 | 0.35 | 0.52 |
| v3_composite | 0.080053 | 0.8 | 0.7 | 0.54 |
| baseline_prereg_window_freq | 1.0 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 89 | 1.0 |
| ge_0.01 | 52 | 0.58427 |
| ge_0.1 | 49 | 0.550562 |
| dominance_maxmonthly | 49 | 0.550562 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": -0.110278, "rho_baseline": 1.0, "delta_point": -1.110278, "delta_block_bootstrap_mean": -1.068466, "delta_ci95": [-1.297955, -0.811319], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

**S4 (stratum B block level):** {"n_blocks": 37, "spearman_block_mean_dapt_vs_outcome": -0.105463, "spearman_block_mean_carryforward_vs_outcome": 1.0, "increment": -1.105463, "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)"}

## Acceptance comparison against the published first pass

- matching metrics: **23/23**

| metric | evaluator | published | match |
|---|---:|---:|---|
| n_window_sequences | 3145 | 3145 | OK |
| n_candidates | 552 | 552 | OK |
| base_rate | 0.105072 | 0.105072 | OK |
| dapt_pllr.spearman | 0.208574 | 0.208574 | OK |
| dapt_pllr.p@10 | 0.6 | 0.6 | OK |
| dapt_pllr.p@20 | 0.35 | 0.35 | OK |
| dapt_pllr.p@50 | 0.22 | 0.22 | OK |
| v3_composite.spearman | 0.121001 | 0.121001 | OK |
| v3_composite.p@10 | 0.3 | 0.3 | OK |
| v3_composite.p@20 | 0.3 | 0.3 | OK |
| v3_composite.p@50 | 0.2 | 0.2 | OK |
| v3_fitness.spearman | 0.084058 | 0.084058 | OK |
| v3_fitness.p@10 | 0.3 | 0.3 | OK |
| v3_fitness.p@20 | 0.3 | 0.3 | OK |
| v3_fitness.p@50 | 0.22 | 0.22 | OK |
| baseline_last_train_freq.spearman | 0.20165 | 0.20165 | OK |
| baseline_last_train_freq.p@10 | 0.9 | 0.9 | OK |
| baseline_last_train_freq.p@20 | 0.9 | 0.9 | OK |
| baseline_last_train_freq.p@50 | 0.64 | 0.64 | OK |
| baseline_train_max_freq.spearman | 0.210009 | 0.210009 | OK |
| baseline_train_max_freq.p@10 | 0.5 | 0.5 | OK |
| baseline_train_max_freq.p@20 | 0.35 | 0.35 | OK |
| baseline_train_max_freq.p@50 | 0.4 | 0.4 | OK |
