# G27 pre-registration v2 - evaluation (rehearsal_split)

- payload hash verified: **True**
- outcome window: 2026-01-01 .. 2026-09-01 (36483 sequences)
- evaluable (>= 500 sequences): **True**

## stratum_a_cohort (n=552, blocks=529)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | 0.271099 | 0.6 | 0.35 | 0.22 |
| v3_composite | 0.181578 | 0.3 | 0.3 | 0.2 |
| v3_fitness | 0.123604 | 0.3 | 0.3 | 0.22 |
| baseline_last_train_freq | 0.173766 | 0.9 | 0.9 | 0.64 |
| baseline_train_max_freq | 0.215815 | 0.5 | 0.35 | 0.4 |
| baseline_prereg_window_freq | 0.752065 | 1.0 | 1.0 | 0.98 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 223 | 0.403986 |
| ge_0.01 | 58 | 0.105072 |
| ge_0.1 | 37 | 0.067029 |
| dominance_maxmonthly | 35 | 0.063406 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": 0.271099, "rho_baseline": 0.752065, "delta_point": -0.480965, "delta_block_bootstrap_mean": -0.479932, "delta_ci95": [-0.577173, -0.380898], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

## stratum_b_novel (n=89, blocks=37)

| ranking | Spearman | p@10 | p@20 | p@50 |
|---|---:|---:|---:|---:|
| dapt_pllr | -0.047137 | 0.4 | 0.4 | 0.56 |
| v3_composite | 0.039892 | 0.8 | 0.7 | 0.56 |
| baseline_prereg_window_freq | 0.968568 | 1.0 | 1.0 | 1.0 |

| hit definition | n hits | rate |
|---|---:|---:|
| appearance_ge1 | 74 | 0.831461 |
| ge_0.01 | 54 | 0.606742 |
| ge_0.1 | 49 | 0.550562 |
| dominance_maxmonthly | 49 | 0.550562 |

**P1 (primary):** {"ranking": "dapt_pllr", "rho_model": -0.047137, "rho_baseline": 0.968568, "delta_point": -1.015706, "delta_block_bootstrap_mean": -0.901724, "delta_ci95": [-1.199644, -0.480527], "n_bootstrap": 2000, "seed": 20260914, "significant_positive": false}

**S4 (stratum B block level):** {"n_blocks": 37, "spearman_block_mean_dapt_vs_outcome": -0.007679, "spearman_block_mean_carryforward_vs_outcome": 0.902875, "increment": -0.910554, "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)"}

