# G16 Surveillance Report — deterministic risk ranking

Batch: g16 | sequences 131381 | unique mutations 1057 | escape channel v3_LY_CoV1404_escape

Thresholds (Stage 2 calibration): risk_z >= 2.0, escape_z >= 1.5, DAPT-PLLR decile >= 0.9

## Top fitness-risk mutations
| mutation | risk_z | z_esc | dapt decile | batch share | in 2023-25 VOC |
|---|---|---|---|---|---|
| K444E | 1.423 | 4.38 | 0.898 | 0.0 | False |
| K444M | 1.399 | 4.13 | 0.879 | 0.0 | False |
| K444Q | 1.391 | 4.03 | 0.683 | 0.0 | False |
| K444V | 1.259 | 4.23 | 0.417 | 0.0 | False |
| K444G | 1.241 | 4.24 | 0.139 | 0.0001 | False |
| K444T | 1.23 | 4.14 | 0.898 | 0.0002 | False |
| K444S | 1.221 | 4.20 | 0.515 | 0.0001 | False |
| V445Q | 1.211 | 3.11 | 0.127 | 0.0004 | False |
| V445H | 1.192 | 3.11 | 0.058 | 0.2008 | True |
| K444R | 1.186 | 3.85 | 0.961 | 0.6573 | True |

## Top escape-risk mutations (LY-CoV1404)
- K444E: escape_z 4.38 (risk 1.423)
- K444G: escape_z 4.24 (risk 1.241)
- K444V: escape_z 4.23 (risk 1.259)
- K444S: escape_z 4.20 (risk 1.221)
- K444T: escape_z 4.14 (risk 1.23)
- K444M: escape_z 4.13 (risk 1.399)
- K444Q: escape_z 4.03 (risk 1.391)
- K444N: escape_z 3.94 (risk 1.157)
- K444R: escape_z 3.85 (risk 1.186)
- V445C: escape_z 3.32 (risk 0.974)

## Top emergence (batch prevalence)

- S373P: count 131246/131381 (dapt decile 0.969)
- D405N: count 131216/131381 (dapt decile 0.975)
- S375F: count 131093/131381 (dapt decile 0.92)
- N460K: count 131008/131381 (dapt decile 0.924)
- R408S: count 130977/131381 (dapt decile 0.949)
- S371F: count 130944/131381 (dapt decile 0.975)
- S477N: count 130917/131381 (dapt decile 0.999)
- K356T: count 130900/131381 (dapt decile 0.957)
- K417N: count 127710/131381 (dapt decile 0.997)
- I332V: count 127391/131381 (dapt decile 0.861)

## Distance of the top-20 fitness set to known lineages
| lineage | jaccard | cosine | overlap |
|---|---|---|---|
| XBB.1.5 | 0.0244 | 0.0477 | V445P |
| JN.1 | 0.0222 | 0.0439 | V445H |
| KP.3 | 0.0213 | 0.0423 | V445H |
| XEC | 0.0213 | 0.0423 | V445H |
| LP.8.1 | 0.0208 | 0.0415 | V445R |
| NB.1.8.1 | 0.0208 | 0.0415 | V445H |
| XFG | 0.0408 | 0.0803 | K444R, V445R |

*Security boundary: natural sequences only; this report ranks observed mutations and never proposes sequence designs.*

