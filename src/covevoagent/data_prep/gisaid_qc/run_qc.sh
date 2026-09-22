#!/usr/bin/env bash
# GISAID export QC -- $QC_DIR/run_qc.sh
# Checks header validity, accession format, date padding, N-content and length.
# Paths come from the environment; see docs/DATA.md.
set -uo pipefail

GISAID_ROOT="${GISAID_ROOT:-${COVEVOAGENT_DATA:-$PWD}/gisaid_full}"
QC_DIR="${QC_DIR:-$GISAID_ROOT/_qc}"
mkdir -p "$QC_DIR"
cd "$GISAID_ROOT" || { echo "no such directory: $GISAID_ROOT" >&2; exit 1; }

# Per-file FASTA QC in parallel; writes _qc/<file>.qc.txt and _qc/<file>.epi.txt
set -u
run_one() {
  f="$1"
  b=$(basename "$f" .fasta)
  awk -v EPIF="$QC_DIR/$b.epi.txt" \
      -f "$(dirname "${BASH_SOURCE[0]}")"/qc_fasta.awk "$f" \
      > "$QC_DIR/$b.qc.txt" \
      2> "$QC_DIR/$b.err"
}
export -f run_one
ls */gisaid_fasta_*.fasta | xargs -P 16 -I{} bash -c 'run_one "$@"' _ {}
echo "QC done: $(ls _qc/*.qc.txt 2>/dev/null | wc -l) files; errors: $(cat _qc/*.err 2>/dev/null | wc -l) lines"
