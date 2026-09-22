# G27 pre-registration v2 - evaluation (primary)

- payload hash verified: **True**
- outcome window: 2026-09-12 .. 2027-03-31 (0 sequences)
- evaluable (>= 500 sequences): **False**

## stratum_a_cohort (n=552, blocks=529)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | nan | 0.0 | 0.0 | 0.0 |
| v3_composite | nan | 0.0 | 0.0 | 0.0 |
| v3_fitness | nan | 0.0 | 0.0 | 0.0 |
| baseline_last_train_freq | nan | 0.0 | 0.0 | 0.0 |
| baseline_train_max_freq | nan | 0.0 | 0.0 | 0.0 |
| baseline_prereg_window_freq | nan | 0.0 | 0.0 | 0.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 0 | 0.0 |
| ge_0.01 | 0 | 0.0 |
| ge_0.1 | 0 | 0.0 |
| dominance_maxmonthly | 0 | 0.0 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": NaN, "rho_baseline": NaN, "delta_point": NaN, "delta_block_bootstrap_mean": NaN, "delta_ci95": [NaN, NaN], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

## stratum_b_novel (n=89, blocks=37)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | nan | 0.0 | 0.0 | 0.0 |
| v3_composite | nan | 0.0 | 0.0 | 0.0 |
| baseline_prereg_window_freq | nan | 0.0 | 0.0 | 0.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 0 | 0.0 |
| ge_0.01 | 0 | 0.0 |
| ge_0.1 | 0 | 0.0 |
| dominance_maxmonthly | 0 | 0.0 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": NaN, "rho_baseline": NaN, "delta_point": NaN, "delta_block_bootstrap_mean": NaN, "delta_ci95": [NaN, NaN], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

**S4 (stratum B block level):** {"n_blocks": 37, "spearman_block_mean_dapt_vs_outcome": NaN, "spearman_block_mean_carryforward_vs_outcome": NaN, "increment": NaN, "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)"}

