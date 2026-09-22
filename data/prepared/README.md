# `data/prepared/` — the DMS train/valid/test splits

These are the splits the released configurations read by path. They are shipped
so that the published per-target metrics can be reproduced **without GISAID
access**.

## Why these are redistributable

Every row derives from a **published, public deep-mutational-scanning dataset**
plus the SARS-CoV-2 reference sequence. Specifically:

| column group | source |
|---|---|
| `score`, `score_raw`, `score_transform`, `phenotype`, `assay_name`, `target` | Starr / Bloom-lab RBD DMS releases (`processed_ACE2_binding_data_v2.csv`, `processed_RBD_expression_data_v2.csv`, `Starr_LYCoV1404_escape_long_format_data_v2.csv`) — recorded per row in the `source_file` column |
| `wt_sequence`, `sequence`, `mutant_sequence` | the RBD of the stated `target` background |
| `augmented_wt_sequence`, `augmented_mutant_sequence`, `flank_source` | `flank_source` is `Wuhan_Hu_1_WT` for every row — the reference sequence, not a circulating isolate |
| `raw_esm_pllr`, `dapt_pllr`, `site_total_escape`, `site_max_escape`, `delta_*` | **computed by this project** |
| `position`, `wt_aa`, `mut_aa`, `mutation`, `split` | derived from the above |

**There are no GISAID accessions and no GISAID-derived sequences in these files.**
Verified mechanically, per file, over every table here: the GISAID accession prefix
occurs **zero** times anywhere in this directory's data, and `flank_source` takes
exactly one value (`Wuhan_Hu_1_WT`) across the training split — the reference
sequence, not a circulating isolate.

GISAID-derived data — the DAPT pretraining corpus and the prospective sequence
batches — is **not** here and cannot be redistributed; see `docs/DATA.md` for how
to obtain it yourself.

Cite the upstream DMS studies when you use these files; `docs/LICENSE_AND_ATTRIBUTION.md`
lists them.

## Contents

| Path | Rows (incl. header) | Columns | Read by |
|---|---:|---:|---|
| `dms_v3/dms_v3_train.tsv` | 23,287 | 53 | `training/configs/sft_v3_*.yaml` |
| `dms_v3/dms_v3_valid.tsv` | 2,999 | 53 | same |
| `dms_v3/dms_v3_test.tsv` | 2,717 | 53 | same — **this is the 2,716-row test split the paper's per-target numbers are computed on** |
| `dms_v2/position_holdout_noextreme/*` | train 23,287 / valid 2,999 / test 2,717 | 41 | `training/configs/sft_v2_position_noextreme.yaml` |
| `multi_antibody/multi_ab_*.tsv` | train 10,520 / valid 1,464 / test 1,667 | 37 | `training/configs/sft_v3_multi_antibody.yaml`, `sft_v4_escape_stageD*.yaml` |
| `tier2_panel/tier2_*.tsv` | train 33,045 / valid 4,587 / test 5,228 | 41 | `training/configs/sft_v4_escape_stageE.yaml` |
| `le2021_06/dms_v3_le2021_06_*.dapt_final.tsv` | train 6,139 / valid 757 / test 647 | 53 | `training/configs/sft_v3_le2021_06.yaml` — the rolling-origin leg (Table 9 / stale-baseline analysis) |

`dms_v2/position_holdout_noextreme/` also carries the outlier-filter report and the
rows that filtering removed, so the filtering step is auditable rather than opaque.

## SHA-256

```
d23ccfa42fdd1ccbf2780049f47387a5cb802e6d369e37cc396f90fe63150d29  dms_v2/position_holdout_noextreme/dms_v2_position_noextreme_test.tsv
cefb32fd066eee84314e5ccd4cad7159402e4d4873e0e8598bd45902050a857f  dms_v2/position_holdout_noextreme/dms_v2_position_noextreme_train.tsv
1a7980f326ff674769f903142836ff6c708d9fbca54f3490e016d159d13728cc  dms_v2/position_holdout_noextreme/dms_v2_position_noextreme_valid.tsv
cd1c4d73292c9447610ddea93a53159fd251a07708ccffd42063b9fe7c7b4483  dms_v3/dms_v3_test.tsv
3e24b148fe99b490df965b6d69d22c0d46b9e5e1ee2e44768c3f30745694c980  dms_v3/dms_v3_train.tsv
89a9df568666cc668d2cc31303e715ba75f971218b3b0b638b989c2e75876d03  dms_v3/dms_v3_valid.tsv
8a7cc0c90547e298c8d968e4ea19950ec444301b53430e832974a06adeb852c3  le2021_06/dms_v3_le2021_06_test.dapt_final.tsv
62e1f808dee67d6c6badb3821de020c9988e094d86326e46204b83e985667bca  le2021_06/dms_v3_le2021_06_train.dapt_final.tsv
4e16223f4d696db480bd1b80f2f666978a7c02f76d2a6f425154c09cb0c25d10  le2021_06/dms_v3_le2021_06_valid.dapt_final.tsv
0f8a54b282040cccbe5fc62292a2078a512e3828f0e49bb5ee7929decda5172f  multi_antibody/multi_ab_test.tsv
29aea97eed0c89305b971efcd23a3b264fdf3ff59528eb651105805f6aa11c9f  multi_antibody/multi_ab_train.tsv
6db6f0450cdfe4539e7ec55a47f9b3fac31d461cdfda5b2ae5537949a4c97372  multi_antibody/multi_ab_valid.tsv
4b15ac86c19a91d442f6c100806a39f8eddc2316383c354640394a63bac81616  tier2_panel/tier2_test.tsv
323732251c3361b8628c84032e94bb7c497353494e57cc189a1296ce8dfeffb5  tier2_panel/tier2_train.tsv
b51a6f831468e1e32edce76d6da77fc5f4e7a0761496841b647313e2a90dfd1d  tier2_panel/tier2_valid.tsv
```

`dms_v3_train.tsv`'s hash matches the value the project's pre-submission audit
recorded for that file, so the shipped bytes are the bytes the training run read.

## Rebuilding them instead

If you would rather build these from the upstream DMS releases yourself:

```bash
python -m covevoagent.training.prepare_dms_v2_splits --help      # standardise the three raw DMS tables
python -m covevoagent.training.split_dms_dataset --help          # make train/valid/test splits
python -m covevoagent.training.prepare_dms_v3_features --help    # add PLLR and site-level features
```

Note the ordering caveat: the `raw_esm_pllr` and `dapt_pllr` feature columns in the
shipped files were computed with the **same frozen models** the paper reports, so a
rebuild using different weights will not reproduce these files byte-for-byte even
though the splits will be identical.
