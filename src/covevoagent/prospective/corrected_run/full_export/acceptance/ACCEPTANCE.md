# Full-depth prospective leg — acceptance

Manifest: `batch_manifest.tsv` (131,381 rows). Independent recomputation; the published endpoint is reproduced from the manifest without reusing the metrics script.

- reproduction diffs vs `prospective_metrics.json`: **0** (exact)
- novel mutation-sequence pair share: **0.0229** (published 0.0229)

| variant | n seqs | hits | base | DAPT p@10 | v3 p@10 | prevalence p@10 | DAPT ρ | prevalence ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **published (all QC)** | 131,381 | 53 | 0.096 | 0.60 | 0.30 | 0.90 | 0.287 | 0.108 |
| QC good+mediocre only | 121,384 | 53 | 0.096 | 0.60 | 0.30 | 0.90 | 0.255 | 0.073 |
| drop under-ascertained tail (≥2026-07) | 127,275 | 51 | 0.092 | 0.60 | 0.30 | 0.90 | 0.289 | 0.107 |
| high-volume core (to 2026-03) | 119,482 | 50 | 0.091 | 0.60 | 0.30 | 0.90 | 0.287 | 0.101 |
| month-balanced (2,000-weight) | — | 52 | 0.094 | 0.60 | 0.30 | 0.90 | 0.288 | 0.119 |

## Strictly ordered W1 → W2 (full-depth G30 Q3)

W1 2025-07-10 → 2025-12-31: 94,898 sequences (41 cohort hits at ≥1%). W2 2026-01-01 → 2026-09-01: 36,483 sequences, 53 hits.

| ranking | p@10 | p@20 | p@50 | Spearman vs W2 freq |
|---|---:|---:|---:|---:|
| persistence_baseline | 1.00 | 1.00 | 1.00 | 0.758 |
| pred_fitness_plus_escape | 0.30 | 0.30 | 0.20 | 0.242 |
| pred_fitness | 0.30 | 0.30 | 0.22 | 0.173 |
| dapt_pllr | 0.60 | 0.35 | 0.22 | 0.288 |
| baseline_last_train_freq | 0.90 | 0.90 | 0.64 | 0.153 |
| baseline_train_max_freq | 0.50 | 0.35 | 0.40 | 0.250 |
