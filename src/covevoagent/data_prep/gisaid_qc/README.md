# GISAID export QC

Independent checks on a GISAID EpiCoV FASTA export, before any sequence is
scored. They answer a narrow question: *is this export internally consistent and
usable, and what did the cleaning have to throw away?*

The scripts are plain `awk` and `bash`. They read the export in place and write
their reports next to it. Nothing here needs Python, GPU or network access.

## Files

| File | What it does |
|---|---|
| `qc_fasta.awk` | Per-record checks: header shape, `EPI_ISL` accession format, calendar-date validity, ambiguous-base (`N`) fraction, sequence length. Also emits the per-record accession list. |
| `qc2.awk` | Second pass over the same records: counting and duplicate detection. |
| `run_qc.sh` | Runs `qc_fasta.awk` over every `*.fasta` in the export directory, 16 files at a time. Writes `<name>.qc.txt`, `<name>.epi.txt`, `<name>.err` under `_qc/`. |
| `run_qc2.sh` | Runs `qc2.awk` the same way, writing `<name>.qc2.txt`. |
| `run_dates.sh` | Extracts the collection date from every record into `<name>.dates.tsv`, which is what the availability and time-split work is built on. |

## Run

```bash
export GISAID_ROOT=/path/to/gisaid_full     # directory holding the *.fasta shards
export QC_DIR=$GISAID_ROOT/_qc              # optional; defaults to <root>/_qc

bash run_qc.sh && bash run_qc2.sh && bash run_dates.sh
```

Roughly 35 seconds for a ~400,000-record export on 16 cores. All three are
independent, so any one can be run alone.

## What to look at in the output

The checks worth acting on before you score anything:

- **malformed headers** — should be zero. A non-zero count means the export was
  truncated or concatenated incorrectly.
- **invalid accessions** — should be zero.
- **empty calendar days** — a gap in the covered window, which matters because
  the prospective analyses assume contiguous date coverage.
- **duplicate accessions** — if you merged two archives covering adjacent
  windows, expect a band of duplicates at the shared junction. Deduplicate by
  accession before counting anything.
- **`N` fraction over the Spike window** — records that are mostly ambiguous are
  unusable for scoring; the pipeline's own threshold is applied later in
  `build_spike_datasets.py`, but knowing the distribution here tells you how much
  of the export will survive.

## A caution learned the hard way

Two defects in an earlier version of this QC tooling produced plausible-looking
numbers that were wrong. Both are fixed here, and both are worth knowing about
if you write your own checks:

1. **Per-file counting summed into a whole-export total without accounting for
   overlap.** If two archives share a junction, the naive total double-counts the
   shared records. Always deduplicate by accession before summing.
2. **An `awk` accumulator that was not reset between files** carried the last
   file's counts into the next one's report.

The general lesson is the same one that applies to the rest of this project: a QC
number that is not reproducible from the raw file, by a script you can re-run, is
not evidence.

## Relationship to the rest of the pipeline

These checks are **independent** of `build_spike_datasets.py`. That script does
its own filtering and reports what it dropped; this directory is the separate
audit of the raw export. Running both and comparing the counts is the intended
cross-check.
