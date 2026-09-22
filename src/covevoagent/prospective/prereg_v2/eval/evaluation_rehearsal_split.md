# G27 pre-registration v2 - evaluation (rehearsal_split)

- payload hash verified: **True**
- outcome window: 2026-01-01 .. 2026-09-01 (882 sequences)
- evaluable (>= 500 sequences): **True**

## stratum_a_cohort (n=552, blocks=529)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.173274 | 0.6 | 0.35 | 0.22 |
| v3_composite | 0.126011 | 0.3 | 0.3 | 0.2 |
| v3_fitness | 0.083516 | 0.3 | 0.3 | 0.22 |
| baseline_last_train_freq | 0.259072 | 0.9 | 0.9 | 0.64 |
| baseline_train_max_freq | 0.187639 | 0.5 | 0.35 | 0.4 |
| baseline_prereg_window_freq | 0.795472 | 1.0 | 1.0 | 0.98 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 74 | 0.134058 |
| ge_0.01 | 58 | 0.105072 |
| ge_0.1 | 37 | 0.067029 |
| dominance_maxmonthly | 38 | 0.068841 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.173274, "rho_baseline": 0.795472, "delta_point": -0.622199, "delta_block_bootstrap_mean": -0.616647, "delta_ci95": [-0.737336, -0.47487], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

## stratum_b_novel (n=89, blocks=37)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | -0.117174 | 0.4 | 0.35 | 0.52 |
| v3_composite | 0.048255 | 0.8 | 0.7 | 0.54 |
| baseline_prereg_window_freq | 0.892883 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 68 | 0.764045 |
| ge_0.01 | 52 | 0.58427 |
| ge_0.1 | 49 | 0.550562 |
| dominance_maxmonthly | 49 | 0.550562 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": -0.117174, "rho_baseline": 0.892883, "delta_point": -1.010057, "delta_block_bootstrap_mean": -0.748967, "delta_ci95": [-1.181222, 0.101741], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

**S4 (stratum B block level):** {"n_blocks": 37, "spearman_block_mean_dapt_vs_outcome": -0.057957, "spearman_block_mean_carryforward_vs_outcome": 0.535032, "increment": -0.592988, "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)"}

