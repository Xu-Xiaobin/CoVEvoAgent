#!/usr/bin/env bash
# CoVEvoAgent data pipeline -- step 5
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


"$PY" "$SCRIPT" \
  --seed "${SEED:-42}" \
  --progress-every "${PROGRESS_EVERY:-500000}" \
  sample-dapt \
  --clean-table "$OUTDIR/tables/02_clean_sequence_metadata.tsv" \
  --fasta "$SPIKE_FASTA" \
  --outdir "$OUTDIR" \
  --date-min "${DATE_MIN:-2019-12-01}" \
  --date-max "${DATE_MAX:-2025-07-09}" \
  --dapt-min-len "${DAPT_MIN_LEN:-1200}" \
  --dapt-max-x-ratio "${DAPT_MAX_X_RATIO:-0.05}" \
  --mode "${DAPT_MODE:-evaluation}" \
  --eval-train-start "${EVAL_TRAIN_START:-2019-12-01}" \
  --eval-train-end "${EVAL_TRAIN_END:-2022-12-31}" \
  --max-frequency-aware-samples "${MAX_FREQ_SAMPLES:-2000000}" \
  --max-balanced-samples "${MAX_BAL_SAMPLES:-1000000}" \
  --max-per-month "${MAX_PER_MONTH:-50000}" \
  --max-per-lineage-month "${MAX_PER_LINEAGE_MONTH:-5000}" \
  2>&1 | tee "$LOGDIR/05_sample_dapt_${TS}.log"
