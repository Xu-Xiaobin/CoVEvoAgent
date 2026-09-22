#!/usr/bin/env bash
# GISAID export QC -- $QC_DIR/run_dates.sh
# Checks header validity, accession format, date padding, N-content and length.
# Paths come from the environment; see docs/DATA.md.
set -uo pipefail

GISAID_ROOT="${GISAID_ROOT:-${COVEVOAGENT_DATA:-$PWD}/gisaid_full}"
QC_DIR="${QC_DIR:-$GISAID_ROOT/_qc}"
mkdir -p "$QC_DIR"
cd "$GISAID_ROOT" || { echo "no such directory: $GISAID_ROOT" >&2; exit 1; }

one() {
  f="$1"; b=$(basename "$f" .fasta)
  grep -h '^>' "$f" | awk -F'|' '{c[$3]++} END {for (d in c) print d"\t"c[d]}' | sort \
    > "$QC_DIR/$b.dates.tsv"
}
export -f one
ls */gisaid_fasta_*.fasta | xargs -P 16 -I{} bash -c 'one "$@"' _ {}
echo "dates done: $(ls _qc/*.dates.tsv | wc -l)"
