#!/usr/bin/env bash
# Full-length prospective leg (complete GISAID export, 2025-07-10 -> 2026-09-01) - one-shot ACP task (resumable)
#
# Data source: agent/GISAID_2024-09_2025-09.zip + GISAID_2025-09_2026-09.zip
#           (Complete + Collection date complete; 45 date shards; see full_export/README.md)
# Usage: bash agent/prospective_leg/full_export/scripts/run_full_export_acp.sh
#        bash .../run_full_export_acp.sh skip-nextclade     # downstream steps only
# Resumable: resubmitting the same command skips the steps already done.
# Safety boundary: natural sequences are only scored and ranked; no design is ever generated.
set -euo pipefail
# Activate your own conda environment first (e.g. `conda activate <env>`),
# or point CONDA_SH at your conda.sh.
[ -n "${CONDA_SH:-}" ] && source "$CONDA_SH"
conda activate esm_rbd_dapt
export HF_HUB_OFFLINE=1

REPO_ROOT="${COVEVOAGENT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)}"
ROOT="$REPO_ROOT"
FE=$ROOT/agent/prospective_leg/full_export
DATA=$FE/data
NC=$DATA/nextclade_out
G16=$FE/g16
DS=$ROOT/agent/prospective_leg/data/nextclade_dataset   # same dataset as the first run
PY=$(command -v python)
SKIP_NC=${1:-}
mkdir -p "$NC" "$G16"

echo "== [1/5] manifest inputs =="
test -s "$DATA/window_ge20250710.fasta" || { echo "missing window FASTA: run scripts/merge_dedupe.py --min-date 2025-07-10 first"; exit 1; }
echo "   window FASTA: $(grep -c '^>' "$DATA/window_ge20250710.fasta") sequences / $(du -h "$DATA/window_ge20250710.fasta" | cut -f1)"

echo "== [2/5] nextclade (alignment + translation + mutation calling) =="
if [ "$SKIP_NC" = "skip-nextclade" ] && [ -s "$NC/nextclade.cds_translation.S.fasta" ]; then
  echo "   skipped (already exists)"
elif [ -s "$NC/nextclade.tsv" ] && [ "$NC/nextclade.tsv" -nt "$DATA/window_ge20250710.fasta" ]; then
  echo "   skipped (output newer than input)"
else
  nextclade run --input-dataset "$DS" --output-all "$NC" -j "${NC_JOBS:-32}" "$DATA/window_ge20250710.fasta"
fi

echo "== [3/5] reference-coordinate RBD manifest =="
if [ -s "$G16/batch_manifest.tsv" ] && [ "$G16/batch_manifest.tsv" -nt "$NC/nextclade.tsv" ]; then
  echo "   skipped (already exists)"
else
  "$PY" "$FE/scripts/build_manifest_full.py" \
    --nextclade-s "$NC/nextclade.cds_translation.S.fasta" \
    --nextclade-tsv "$NC/nextclade.tsv" \
    --metadata "$DATA/metadata_from_headers.tsv" \
    --out "$G16/batch_manifest.tsv"
fi

echo "== [4/5] G16 score (frozen raw/DAPT PLLR + v3 ckpt-800) =="
if [ -s "$G16/scores.tsv" ]; then
  echo "   skipped (already exists)"
else
  ( cd "$ROOT/esm_ft/esm_rbd_dapt" && "$PY" scripts/g16_surveillance_loop.py score \
      --manifest "$G16/batch_manifest.tsv" --outdir "$G16" --batch-size "${SCORE_BS:-64}" )
fi

echo "== [5/5] rank + prospective metrics =="
if [ ! -s "$G16/risk_rank.json" ]; then
  ( cd "$ROOT/esm_ft/esm_rbd_dapt" && "$PY" scripts/g16_surveillance_loop.py rank \
      --scores "$G16/scores.tsv" --manifest "$G16/batch_manifest.tsv" --outdir "$G16" )
fi
"$PY" "$FE/scripts/prospective_metrics_full.py" --leg-dir "$FE" --window-start 2025-07-10

echo "== done =="
echo "outputs: $G16/{scores.tsv,risk_rank.json,surveillance_report.md}"
echo "      $FE/{prospective_metrics.json,prospective_report.md,ingest_report.json}"
