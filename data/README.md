# `data/` — your input data goes here

This directory holds the datasets the code reads, resolved through the
`COVEVOAGENT_DATA` environment variable (default: this directory).

**`prepared/` is shipped** — it contains the DMS train/valid/test splits the released
configurations read by path. They are built from published DMS datasets and the
reference sequence, with no GISAID content, so they can be redistributed; see
`prepared/README.md` for per-column provenance and hashes.

**`antibody/` is shipped too** — antibody structures from public PDB entries and the
Fv sequences and epitope tables derived from them (22 MB). See `antibody/README.md`.

**Everything else here is yours to supply.** GISAID sequence data and GISAID-derived
tables cannot be redistributed, so they are not in the repository.

Nothing sequenced, accessioned or downloaded is committed to version control —
see `docs/DATA.md` for why, and for the exact upstream sources and export
filters to use.

Typical layout once populated:

```
data/
├── spikeprot0723/spikeprot0723.fasta        GISAID Spike protein export (DAPT corpus)
├── metadata.tsv                             matching GISAID metadata
├── variants/gisaid_variants_statistics.tsv  GISAID variant statistics
├── prepared/                                DMS splits and RBD tables built by the pipeline
│   ├── dms_v3/{dms_v3_train,dms_v3_valid,dms_v3_test}.tsv
│   ├── dms_v2/
│   ├── multi_antibody/
│   ├── tier2_panel/
│   └── full_seqid_aligned/
├── antibody/                                PDB-derived Fv sequences and epitope distances
├── benchmark/                               ProteinGym and non-SARS-CoV-2 DMS panels
└── gisaid_full/                             prospective-leg exports
```

If you already keep these elsewhere, do not move them — point the code at them:

```bash
export COVEVOAGENT_DATA=/path/to/your/data
```

Outputs never land here; they go to `COVEVOAGENT_OUTPUT`.
