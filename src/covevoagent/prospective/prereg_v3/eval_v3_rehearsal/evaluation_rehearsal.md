# G27 pre-registration v2 - evaluation (rehearsal)

- payload hash verified: **True**
- outcome window: 2025-07-10 .. 2026-09-01 (131381 sequences)
- evaluable (>= 500 sequences): **True**

## stratum_a_cohort (n=552, blocks=528)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.286693 | 0.6 | 0.35 | 0.22 |
| v3_composite | 0.169582 | 0.3 | 0.3 | 0.2 |
| v3_fitness | 0.11745 | 0.3 | 0.3 | 0.22 |
| baseline_last_train_freq | 0.107842 | 0.9 | 0.9 | 0.64 |
| baseline_train_max_freq | 0.259453 | 0.5 | 0.35 | 0.4 |
| baseline_prereg_window_freq | 1.0 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 316 | 0.572464 |
| ge_0.01 | 53 | 0.096014 |
| ge_0.1 | 34 | 0.061594 |
| dominance_maxmonthly | 31 | 0.056159 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.286693, "rho_baseline": 1.0, "delta_point": -0.713307, "delta_block_bootstrap_mean": -0.714673, "delta_ci95": [-0.795974, -0.632202], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

## stratum_b_novel (n=238, blocks=187)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.196017 | 0.0 | 0.0 | 0.0 |
| v3_composite | 0.077127 | 0.1 | 0.05 | 0.02 |
| baseline_prereg_window_freq | 1.0 | 0.2 | 0.1 | 0.04 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 238 | 1.0 |
| ge_0.01 | 2 | 0.008403 |
| ge_0.1 | 1 | 0.004202 |
| dominance_maxmonthly | 1 | 0.004202 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.196017, "rho_baseline": 1.0, "delta_point": -0.803983, "delta_block_bootstrap_mean": -0.805438, "delta_ci95": [-0.943944, -0.680285], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

**S4 (stratum B block level):** {"n_blocks": 187, "spearman_block_mean_dapt_vs_outcome": 0.152344, "spearman_block_mean_carryforward_vs_outcome": 0.984493, "increment": -0.832149, "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)"}

## Acceptance comparison against the published first pass

- matching metrics: **16/23**

| metric | evaluator | published | match |
|---|---:|---:|---|
| n_window_sequences | 131381 | 3145 | MISMATCH |
| n_candidates | 552 | 552 | OK |
| base_rate | 0.096014 | 0.105072 | MISMATCH |
| dapt_pllr.spearman | 0.286693 | 0.208574 | MISMATCH |
| dapt_pllr.p@10 | 0.6 | 0.6 | OK |
| dapt_pllr.p@20 | 0.35 | 0.35 | OK |
| dapt_pllr.p@50 | 0.22 | 0.22 | OK |
| v3_composite.spearman | 0.169582 | 0.121001 | MISMATCH |
| v3_composite.p@10 | 0.3 | 0.3 | OK |
| v3_composite.p@20 | 0.3 | 0.3 | OK |
| v3_composite.p@50 | 0.2 | 0.2 | OK |
| v3_fitness.spearman | 0.11745 | 0.084058 | MISMATCH |
| v3_fitness.p@10 | 0.3 | 0.3 | OK |
| v3_fitness.p@20 | 0.3 | 0.3 | OK |
| v3_fitness.p@50 | 0.22 | 0.22 | OK |
| baseline_last_train_freq.spearman | 0.107842 | 0.20165 | MISMATCH |
| baseline_last_train_freq.p@10 | 0.9 | 0.9 | OK |
| baseline_last_train_freq.p@20 | 0.9 | 0.9 | OK |
| baseline_last_train_freq.p@50 | 0.64 | 0.64 | OK |
| baseline_train_max_freq.spearman | 0.259453 | 0.210009 | MISMATCH |
| baseline_train_max_freq.p@10 | 0.5 | 0.5 | OK |
| baseline_train_max_freq.p@20 | 0.35 | 0.35 | OK |
| baseline_train_max_freq.p@50 | 0.4 | 0.4 | OK |
