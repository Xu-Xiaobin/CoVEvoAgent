#!/usr/bin/env bash
# CoVEvoAgent data pipeline -- step 2
# Paths come from the environment; see docs/DATA.md. Nothing here is machine-specific.
set -euo pipefail

REPO_ROOT="${COVEVOAGENT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"
DATA_ROOT="${COVEVOAGENT_DATA:-$REPO_ROOT/data}"
CACHE_ROOT="${COVEVOAGENT_CACHE:-$REPO_ROOT/.cache}"
SCRIPT="$REPO_ROOT/src/covevoagent/data_prep/build_spike_datasets.py"
OUTDIR="${OUTDIR:-$CACHE_ROOT/data_processing}"
LOGDIR="$OUTDIR/logs"
mkdir -p "$LOGDIR"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
PY="${PYTHON:-python}"

# Raw inputs (see docs/DATA.md for how to obtain these)
SPIKE_FASTA="${SPIKE_FASTA:-$DATA_ROOT/spikeprot0723/spikeprot0723.fasta}"
SPIKE_METADATA="${SPIKE_METADATA:-$DATA_ROOT/metadata.tsv}"
VARIANTS_TSV="${VARIANTS_TSV:-$DATA_ROOT/variants/gisaid_variants_statistics.tsv}"


"$PY" "$SCRIPT" --progress-every "${PROGRESS_EVERY:-500000}" clean-metadata \
  --metadata "$SPIKE_METADATA" \
  --outdir "$OUTDIR" \
  --date-min "${DATE_MIN:-2019-12-01}" \
  --date-max "${DATE_MAX:-2025-07-09}" \
  2>&1 | tee "$LOGDIR/02_clean_metadata_${TS}.log"
