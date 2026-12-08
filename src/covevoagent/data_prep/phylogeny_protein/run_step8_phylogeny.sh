#!/usr/bin/env bash
set -euo pipefail

# Activate your own conda environment first (e.g. `conda activate <env>`),
# or point CONDA_SH at your conda.sh.
[ -n "${CONDA_SH:-}" ] && source "$CONDA_SH"
conda activate covevoagent

REPO_ROOT="${COVEVOAGENT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
CACHE_ROOT="${COVEVOAGENT_CACHE:-$REPO_ROOT/.cache}"
ROOT="$CACHE_ROOT"
INPUT_DIR="${ROOT}/data_processing/output"
WORK_DIR="${ROOT}/data_processing/output/step8_phylogeny"
SCRIPT_DIR="${ROOT}/data_processing/step8_phylogeny"
THREADS="${THREADS:-16}"

mkdir -p "${WORK_DIR}/logs"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="${WORK_DIR}/logs/step8_phylogeny_${TS}.log"

exec > >(tee -a "${LOG}") 2>&1

echo "[Step 8] start=$(date -u --iso-8601=seconds)"
echo "[Step 8] threads=${THREADS}"

python "${SCRIPT_DIR}/prepare_step8_phylogeny.py" \
  --fasta "${INPUT_DIR}/fasta/04_tree_subset.fasta" \
  --metadata "${INPUT_DIR}/tables/06_tree_subset_metadata.tsv" \
  --reference-fasta "${ROOT}/data/spikeprot0723/spikeprot0723.fasta" \
  --reference-id EPI_ISL_402124 \
  --output-dir "${WORK_DIR}"

mafft \
  --thread "${THREADS}" \
  --retree 1 \
  --maxiterate 0 \
  --anysymbol \
  "${WORK_DIR}/step8_haplotypes_with_reference.fasta" \
  > "${WORK_DIR}/step8_spike_haplotypes_aligned.fasta"

FastTree \
  -wag \
  -gamma \
  -mlnni 4 \
  "${WORK_DIR}/step8_spike_haplotypes_aligned.fasta" \
  > "${WORK_DIR}/step8_spike_fasttree_unrooted.nwk"

python "${SCRIPT_DIR}/analyze_step8_tree.py" \
  --alignment "${WORK_DIR}/step8_spike_haplotypes_aligned.fasta" \
  --tree "${WORK_DIR}/step8_spike_fasttree_unrooted.nwk" \
  --haplotype-summary "${WORK_DIR}/step8_haplotype_summary.tsv" \
  --sample-map "${WORK_DIR}/step8_sample_to_haplotype.tsv" \
  --output-dir "${WORK_DIR}" \
  --top-lineages 20

echo "[Step 8] end=$(date -u --iso-8601=seconds)"
echo "[Step 8] log=${LOG}"
