# G27 pre-registration v2 - evaluation (rehearsal_split)

- payload hash verified: **True**
- outcome window: 2026-01-01 .. 2026-09-01 (36483 sequences)
- evaluable (>= 500 sequences): **True**

## stratum_a_cohort (n=552, blocks=528)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.287889 | 0.6 | 0.35 | 0.22 |
| v3_composite | 0.242028 | 0.3 | 0.3 | 0.2 |
| v3_fitness | 0.173339 | 0.3 | 0.3 | 0.22 |
| baseline_last_train_freq | 0.152545 | 0.9 | 0.9 | 0.64 |
| baseline_train_max_freq | 0.250406 | 0.5 | 0.35 | 0.4 |
| baseline_prereg_window_freq | 0.757696 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 207 | 0.375 |
| ge_0.01 | 53 | 0.096014 |
| ge_0.1 | 34 | 0.061594 |
| dominance_maxmonthly | 31 | 0.056159 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.287889, "rho_baseline": 0.757696, "delta_point": -0.469807, "delta_block_bootstrap_mean": -0.469872, "delta_ci95": [-0.56341, -0.373352], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

## stratum_b_novel (n=238, blocks=187)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.105822 | 0.0 | 0.0 | 0.0 |
| v3_composite | 0.127063 | 0.1 | 0.05 | 0.02 |
| baseline_prereg_window_freq | 0.190172 | 0.2 | 0.1 | 0.04 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 75 | 0.315126 |
| ge_0.01 | 2 | 0.008403 |
| ge_0.1 | 1 | 0.004202 |
| dominance_maxmonthly | 1 | 0.004202 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.105822, "rho_baseline": 0.190172, "delta_point": -0.08435, "delta_block_bootstrap_mean": -0.084513, "delta_ci95": [-0.285203, 0.128592], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

**S4 (stratum B block level):** {"n_blocks": 187, "spearman_block_mean_dapt_vs_outcome": 0.05109, "spearman_block_mean_carryforward_vs_outcome": 0.188028, "increment": -0.136938, "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)"}

