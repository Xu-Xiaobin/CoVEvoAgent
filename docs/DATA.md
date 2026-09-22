# Data: what you must obtain, and how it is prepared

CoVEvoAgent runs on **natural sequences only**. This document lists the data the pipeline consumes,
states plainly which pieces are **not** redistributed with this repository and why, gives the exact
upstream sources for each, and describes the eight-step preparation pipeline that turns raw GISAID
exports into the training corpus and the time splits.

---

## 1. Shipped versus not shipped

| Data | Redistributed here? | Where to get it |
|---|---|---|
| The three released model checkpoints | **Yes** | `models/checkpoints/` — see [`MODELS.md`](MODELS.md) |
| ESM2-650M base weights (~2.6 GB) | **No** | Hugging Face `facebook/esm2_t33_650M_UR50D` (MIT) |
| GISAID sequences (training corpus and evaluation batches) | **No** | Your own GISAID EpiCoV export — terms forbid redistribution |
| GISAID-derived tables (frequency, haplotype, variant statistics) | **No** | Rebuild from your export |
| DMS split tables the configs read | **Yes** | `data/prepared/` — 116 MB, no GISAID content; see its README |
| Antibody structures and derived tables | **Yes** | `data/antibody/` — 22 MB, PDB entries 7MMO/7MM0 and eight NY-mAb structures; see its README |
| Third-party DMS and serology datasets | **No** | Original sources (section 4) |
| Figure panel CSVs (frozen numerical record) | **Yes** | `manuscript/figures/data/` |

---

## 2. Why the sequence data is not here

GISAID's **Database Access Agreement does not permit redistribution** of the sequences or of
sequence-derived tables. That restriction is the reason this repository ships code, configs and
checkpoints, but no sequence data and no frequency tables. Every user must obtain their own export
under their own GISAID credentials.

### The exact export the paper used

| Property | Value |
|---|---|
| Database | GISAID EpiCoV |
| Download type | **Nucleotide Sequences (FASTA)** |
| Filters | "Complete" + "Collection date complete" |
| Records per download | at most **10,000** |
| Snapshot | **2026-09-13 / 2026-09-14** |
| Collection window | **2024-09-01 to 2026-09-01** |
| Shape of the export | two archives, **45** date chunks, **416,178** records in total |

### The DAPT training corpus

The domain-adaptation corpus is the GISAID Spike protein export **`spikeprot0723`**, spanning
**2019-12 to 2025-07**. Only the portion permitted by the time split (section 3, step 6) is used for
training; the rest of the export is not training data.

### Acknowledgements and citation

GISAID's *Citation and Acknowledgement Guide* requires **three** things, and all three are written out
with their authoritative wording in
[`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md) §4 (GISAID). Summary:

**(1) Cite GISAID in the Introduction**, at the first mention of GISAID data. For this work the
pandemics paper is the appropriate one:

> Khare, S., et al (2021) *GISAID's Role in Pandemic Response.* China CDC Weekly, 3(49): 1049-1051.
> [10.46234/ccdcw2021.255](https://doi.org/10.46234/ccdcw2021.255)

**(2) The required acknowledgement, verbatim, as the first sentence of the Acknowledgements section:**

> We gratefully acknowledge all data contributors, i.e., the Authors and their Originating laboratories
> responsible for obtaining the specimens, and their Submitting laboratories for generating the genetic
> sequence and metadata and sharing via the GISAID Initiative, on which this research is based.

**(3) A sequence-set identifier in Materials & Methods / Data Availability**, obtained from GISAID and
quoted in the manuscript.

That identifier is not recorded in this release, and neither is any accession list: the accessions are
GISAID-derived and re-publishing them is itself constrained by the Database Access Agreement. GISAID's
own mechanism for this situation is a permanent, citable identifier for a defined set of sequences and
metadata, which satisfies a journal's data-availability requirement *without* re-publishing accessions.
The export filter documented above defines the set exactly, so an identifier derived from it matches the
sequences actually analysed.

GISAID also operates a **temporary publishing embargo** on data whose submitters have not consented to
third-party release, which covers preprints. That check is made at submission time from the account that
holds the data, not from this release.

---

## 3. The eight-step preparation pipeline

`src/covevoagent/data_prep/steps/01..08*.sh` is a thin shell wrapper around
`src/covevoagent/data_prep/build_spike_datasets.py`, one subcommand per step. All paths come from the
environment; **nothing in these scripts is machine-specific**.

| Step | Script | Subcommand | Purpose |
|---|---|---|---|
| 1 | `01_profile.sh` | `profile` | Profile the raw FASTA and metadata before touching them |
| 2 | `02_clean_metadata.sh` | `clean-metadata` | Clean and normalise the metadata table |
| 3 | `03_index_fasta.sh` | `index-fasta` | Build a FASTA index for random access |
| 4 | `04_build_clean.sh` | `build-clean` | Join sequences to metadata and emit filtering statistics |
| 5 | `05_sample_dapt.sh` | `sample-dapt` | Build the DAPT sample set (`--mode evaluation\|production`) |
| 6 | `06_time_split.sh` | `time-split` | Build the time split (`--train-end`, default **2022-12-31**) |
| 7 | `07_profile_variants.sh` | `profile-variants` | Aggregate variant trends over time |
| 8 | `08_build_tree_subset.sh` | `build-tree-subset` | Build the subset used for tree building (optional) |

Steps 1–7 are the essential path. Step 8 feeds the optional phylogeny legs, which additionally need
external tools (IQ-TREE 2, TreeTime, Nextclade 3.23.0, MMseqs2) that are **not** bundled.

### Raw inputs the steps expect

The step scripts read the following paths by default, each overridable by an environment variable of
the same name:

```
${COVEVOAGENT_DATA}/spikeprot0723/spikeprot0723.fasta          # SPIKE_FASTA
${COVEVOAGENT_DATA}/metadata.tsv                               # SPIKE_METADATA
${COVEVOAGENT_DATA}/variants/gisaid_variants_statistics.tsv    # VARIANTS_TSV
```

Intermediate and derived products are written under `${COVEVOAGENT_CACHE}/data_processing/`, which is
safe to delete and rebuild:

```
${COVEVOAGENT_CACHE}/data_processing/fasta/01_clean_spike_dapt_balanced.fasta
${COVEVOAGENT_CACHE}/data_processing/tables/02_clean_sequence_metadata.tsv
${COVEVOAGENT_CACHE}/data_processing/tables/04_time_split_table.tsv
${COVEVOAGENT_CACHE}/data_processing/splits/{train,valid,test,balanced}_ids.txt
${COVEVOAGENT_CACHE}/data_processing/logs/
```

### Running the pipeline

```bash
export COVEVOAGENT_ROOT=/path/to/CoVEvoAgent_public
export COVEVOAGENT_DATA=/path/to/gisaid
export COVEVOAGENT_CACHE=/path/to/scratch

bash src/covevoagent/data_prep/steps/01_profile.sh
bash src/covevoagent/data_prep/steps/02_clean_metadata.sh
# ... through 07_profile_variants.sh
```

Each step writes a timestamped log under `${COVEVOAGENT_CACHE}/data_processing/logs/`.

**The pipeline was not re-executed end-to-end for this release** — it needs a GISAID export we cannot
redistribute. The scripts are provided as the record of how the released corpus was built.

---

## 4. Third-party DMS and serology data

None of these are redistributed. Obtain each from its original source.

| Dataset | Used for | Upstream source |
|---|---|---|
| Starr et al. SARS-CoV-2 RBD DMS — ACE2 binding, RBD expression, LY-CoV1404 escape | SFT v2/v3 labels, escape labels | Bloom lab, GitHub organisation `jbloomlab` |
| Wilks et al. 2023, *Science* **382**:eadj0070 — antigenic cartography ID50 titres | Serology figures | DOI [10.1126/science.adj0070](https://doi.org/10.1126/science.adj0070) |
| Wang et al. 2024 — antigenic cartography with hamster sera | Serology figures | bioRxiv [10.1101/2024.04.05.588359](https://doi.org/10.1101/2024.04.05.588359); *J Virol* [10.1128/jvi.00948-24](https://doi.org/10.1128/jvi.00948-24) |
| ProteinGym (Notin et al. 2024) substitution assays | Zero-shot benchmark | [proteingym.org](https://proteingym.org) |
| PDB 7MMO (bebtelovimab / LY-CoV1404 Fab + Spike S1) | v4-escape epitope attention prior | [RCSB 7MMO](https://www.rcsb.org/structure/7MMO) |
| PDB 7MM0 (B1-182.1 complex) | Backbone reference only | [RCSB 7MM0](https://www.rcsb.org/structure/7MM0) |
| H3N2 HA (HK19 / Perth09), H5N1 HA, RSV F, rabies G, Lassa GPC, sarbecovirus homolog survey | Cross-antigen generalisation panels | Original publications and repositories |

> **Attribution correction.** This dataset is sometimes mis-cited as "Grewar 2024". **That attribution
> is incorrect** — no author named Grewar exists. The correct
> citation is **Wang et al. 2024**. If you copy a citation from anywhere in this project, use the
> Wang et al. reference above.

> **Provenance caution.** The cross-antigen panels differ in *reagent*, not only in virus: the H3N2
> HK19 panel is monoclonal antibodies while the Perth09 panel is serum. Comparisons across those two
> arms are not comparisons of viral antigenicity. See [`TESTS_AND_LIMITATIONS.md`](TESTS_AND_LIMITATIONS.md).

---

## 5. The DMS split tables — shipped

The released configs read split tables that **are included**, under `data/prepared/`. For the formal
v3 model, for example:

```
${COVEVOAGENT_DATA}/prepared/dms_v3/dms_v3_train.tsv
${COVEVOAGENT_DATA}/prepared/dms_v3/dms_v3_valid.tsv
${COVEVOAGENT_DATA}/prepared/dms_v3/dms_v3_test.tsv
```

They are redistributable because every row derives from a **published** DMS dataset
(Starr/Bloom-lab RBD releases) plus the Wuhan-Hu-1 reference sequence — there are no
GISAID accessions and no GISAID-derived sequences in them. `data/prepared/README.md`
sets out the per-column provenance, the twelve tables, and their SHA-256 values, and
notes that `dms_v3_train.tsv`'s hash matches the value the project's pre-submission
audit recorded, so the shipped bytes are the bytes training read.

They are also rebuildable from the third-party sources in section 4 using the shipped scripts:

| Script | Produces |
|---|---|
| `src/covevoagent/training/prepare_dms_v2_splits.py` | v2 split tables (multi-assay regression) |
| `src/covevoagent/training/prepare_dms_v3_features.py` | v3 feature tables |
| `src/covevoagent/training/prepare_dms_v3_features_foldwise.py` | v3 fold-wise feature tables |
| `src/covevoagent/training/split_dms_dataset.py` | train / valid / test splits |
| `src/covevoagent/training/split_dms_v3_multiseed.py` | multi-seed split variants |

### Expected layout under `${COVEVOAGENT_DATA}`

Assembled from the paths the released configs reference:

```
${COVEVOAGENT_DATA}/
├── spikeprot0723/
│   └── spikeprot0723.fasta                     # DAPT corpus (GISAID Spike protein export)
├── metadata.tsv                                # GISAID metadata for the export
├── variants/
│   └── gisaid_variants_statistics.tsv          # variant trend table
├── antibody/                                   # antibody Fv sequences and epitope distances
│   ├── bebtelovimab_fv.fasta
│   ├── bebtelovimab_epitope_distances.tsv
│   └── multi/
│       ├── tier2_train_fv.fasta
│       └── ny_mabs_fv.fasta
└── prepared/
    ├── dms_v3/{train,valid,test}.tsv                        # formal v3 splits
    ├── dms_v2/position_holdout_noextreme/…                  # v2 position-holdout splits
    ├── multi_antibody/multi_ab_{train,valid,test}.tsv
    ├── tier2_panel/tier2_{train,valid,test}.tsv
    ├── le2021_06/…                                          # early-cutoff splits
    ├── full_seq/rbd_{train,test,time_val}.tsv
    ├── full_seqid_aligned/rbd_{train,test,time_val}.mapping_complete.tsv
    ├── spike_full_windows/spike_{train,test,time_val}.tsv
    └── rbd_{train,test,time_val}.tsv
```

### Columns the DMS tables must carry

The configs name these columns explicitly, so a rebuilt table must match:

| Column (config key) | Meaning |
|---|---|
| `augmented_wt_sequence` | wild-type sequence for the paired encoder |
| `sequence` | mutant sequence |
| `score` | the DMS measurement |
| `assay_name` | assay identifier |
| `target` | target / background identifier |
| `position` | mutated position (1-based) |

A template is shipped at `src/covevoagent/training/configs/dms_template.tsv`.

**Verified vocabulary:** the released v3 and v4 head bundles were trained on exactly **3 assays**
(`ACE2_binding`, `LY_CoV1404_escape`, `RBD_expression`) and **3 targets** (`Wuhan_Hu_1`,
`Omicron_BA1`, `Omicron_BA2`). A rebuilt table naming an assay or target outside that vocabulary will
not have a trained embedding for it. See [`MODELS.md`](MODELS.md).

---

## 6. Leakage discipline

Time is treated as the primary axis of independence, and the released code contains the checks:

| Mechanism | Where |
|---|---|
| Time split with `--train-end` (default **2022-12-31**) | `data_prep/steps/06_time_split.sh` |
| Leakage check for training windows | `src/covevoagent/training/check_time_leakage.py` |
| Sequence-level leakage check | `src/covevoagent/evaluation/check_time_leakage_sequence.py` |
| Deduplication and time-aware splitting | `src/covevoagent/evaluation/dedup_time_split.py`, `cluster_time_split.py` |
| Lockbox preparation | `src/covevoagent/evaluation/prepare_lockbox.py` |
| Lineage holdout lists | `src/covevoagent/evaluation/make_lineage_holdout_list.py` |

One result in this area was **withdrawn**: the lockbox independence claim did not hold, because
**16 of the 20 "held-out" positions already sat in the principal supervised training file**. The code
above is what the authors used to find that out; treat any lockbox split you build with it as requiring
the same audit before you rely on it.

---

## 7. Evaluation batches for the deployment loop

The deployment loop consumes a sequence batch (a FASTA plus a metadata table) and writes a
machine-readable `risk_rank.json`. The evaluation batches used in the paper are GISAID exports and are
therefore **not** redistributable. To build your own batch slice from an export:

```bash
python -m covevoagent.surveillance.make_batch_slice --help
python -m covevoagent.surveillance.surveillance_loop ingest \
  --fasta your_batch.fasta --metadata your_metadata.tsv --outdir output/batch_demo
```

The realistic expectation for this loop is stated in [`USAGE.md`](USAGE.md) and
[`TESTS_AND_LIMITATIONS.md`](TESTS_AND_LIMITATIONS.md): it is a **functional triage** tool, and it is
**not** an emergence forecast.

## Checking a GISAID export before you use it

`src/covevoagent/data_prep/gisaid_qc/` holds standalone `awk`/`bash` checks for header validity,
accession format, date completeness, duplicate accessions, ambiguous-base fraction and sequence
length. Run them on your own export before scoring anything — a duplicate band at an archive
junction, or a gap in date coverage, changes what the downstream analyses mean. See the README in
that directory for what to look at and for two counting defects worth avoiding if you write your own.
