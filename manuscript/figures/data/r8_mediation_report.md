# R8 — Population-Level Case-Count Validation (three-layer mediation)

Model: model dms_sft_v3_le2021_06_rank (fresh scoring via --model_dir) | cutoff 2021-06-30

## Layer 1 — pool hit-rate (top-k fitness vs lineage-defining mutations)
| target | baseline | top1% | top5% | top10% |
|---|---|---|---|---|
| BA.1 | 0.0037 | 0.0526 | 0.0213 | 0.016 |
| BA.2 | 0.004 | 0.0526 | 0.0213 | 0.016 |
| BA.1|BA.2 | 0.0048 | 0.0526 | 0.0213 | 0.016 |

## Layer 2 — GISAID lineage rise (>=10% share)
- BA.1: 2021-12-14 (peak 0.773)
- BA.2: 2021-12-29 (peak 0.888)

## Layer 3 — case-curve indicators
- BA.1 global takeoff 2021-12-06 (+22 w after cutoff)
- BA.2 global takeoff 2022-01-02 (+26 w after cutoff)
- BA.1->BA.2 crossover: 2022-02-13

*Case counts are illustrative only — confounded by testing/policy/reporting lag.*

