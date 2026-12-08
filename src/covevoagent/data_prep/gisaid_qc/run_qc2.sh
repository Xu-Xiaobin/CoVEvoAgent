#!/usr/bin/env bash
# GISAID export QC -- $QC_DIR/run_qc2.sh
# Checks header validity, accession format, date padding, N-content and length.
# Paths come from the environment; see docs/DATA.md.
set -uo pipefail

GISAID_ROOT="${GISAID_ROOT:-${COVEVOAGENT_DATA:-$PWD}/gisaid_full}"
QC_DIR="${QC_DIR:-$GISAID_ROOT/_qc}"
mkdir -p "$QC_DIR"
cd "$GISAID_ROOT" || { echo "no such directory: $GISAID_ROOT" >&2; exit 1; }

one() { f="$1"; b=$(basename "$f" .fasta)
  awk -f "$(dirname "${BASH_SOURCE[0]}")"/qc2.awk "$f" > "$QC_DIR/$b.qc2.txt" 2>&1; }
export -f one
ls */gisaid_fasta_*.fasta | xargs -P 16 -I{} bash -c 'one "$@"' _ {}
echo "qc2 done: $(ls _qc/*.qc2.txt | wc -l)"
