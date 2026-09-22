#!/usr/bin/env bash
# Step 8b nucleotide phylogeny — full pipeline driver (G17), single submission.
#
# Stages:
#   1. extract     20k subset from the 69 GB Spike nucleotide FASTA (~10 min)
#   2. qc_collapse nuc QC + haplotype collapse
#   3. align       Nextclade (codon-aware, reference-based) + gap/ambiguity trim
#   4a. iqtree_ml   IQ-TREE2 -m MFP, ML tree only (~5 h) — split so a killed
#                   job still leaves the ML tree usable
#   4b. iqtree_ufb  IQ-TREE2 -B 1000 --alrt 1000 from the saved ML tree
#                   (bootstrap, hours)
#   5. tree_qc     tips / support / root-to-tip temporal regression
#   6. recomb_scan 3SEQ recombination screening on per-lineage representatives
#   7. treetime    time-calibrated tree on a downsampled tip subset
#   8. annotate    tip annotation + tree / root-to-tip figures
#   9. summary     merge all stage reports into step8b_summary.json
#
# Stages with existing outputs are skipped unless FORCE=1. THREADS defaults
# to 32 (override for your machine). If the job hits a wall-clock limit,
# resubmit the SAME command — completed stages are skipped, the run resumes.
set -euo pipefail

# Activate your own conda environment first (e.g. `conda activate <env>`),
# or point CONDA_SH at your conda.sh.
[ -n "${CONDA_SH:-}" ] && source "$CONDA_SH"
conda activate covevoagent

REPO_ROOT="${COVEVOAGENT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
CACHE_ROOT="${COVEVOAGENT_CACHE:-$REPO_ROOT/.cache}"
ROOT="$CACHE_ROOT"
SCRIPT_DIR="${ROOT}/data_processing/step8b_phylogeny_nuc"
OUTDIR="${OUTDIR:-${ROOT}/data_processing/output/step8b_phylogeny_nuc}"
WORK="${OUTDIR}/work"
LOG="${OUTDIR}/run_step8b_phylogeny.log"
THREADS="${THREADS:-32}"
FORCE="${FORCE:-0}"

NUC_FASTA="${ROOT}/data/hCoV-19_spikenuc0719/spikenuc0719.fasta"
METADATA="${ROOT}/data_processing/output/tables/06_tree_subset_metadata.tsv"
NEXTCLADE_DATASET="${OUTDIR}/nextclade_dataset"

mkdir -p "${WORK}" "${OUTDIR}"
exec > >(tee -a "${LOG}") 2>&1

echo "[Step8b] start=$(date -u --iso-8601=seconds) threads=${THREADS} force=${FORCE}"

run_or_skip() {
    local stage="$1"; shift
    local marker="$1"; shift
    if [[ "${FORCE}" == "1" ]] || [[ ! -f "${marker}" ]]; then
        echo "[Step8b:${stage}] start=$(date -u --iso-8601=seconds)"
        "$@"
        echo "[Step8b:${stage}] end=$(date -u --iso-8601=seconds)"
    else
        echo "[Step8b:${stage}] skip (marker ${marker} exists; FORCE=1 to rerun)"
    fi
}

# ---- Stage 1: extraction -----------------------------------------------
run_or_skip extract "${WORK}/step8b_extraction_report.json" \
    python "${SCRIPT_DIR}/extract_step8b_nuc_subset.py" \
        --fasta "${NUC_FASTA}" \
        --metadata "${METADATA}" \
        --output-dir "${WORK}"

# ---- Stage 2: nuc QC + haplotype collapse ------------------------------
run_or_skip qc_collapse "${WORK}/step8b_nuc_qc_report.json" \
    python "${SCRIPT_DIR}/qc_collapse_step8b_nuc.py" \
        --fasta "${WORK}/step8b_extracted_subset.fasta" \
        --metadata "${METADATA}" \
        --output-dir "${WORK}"

# ---- Stage 3: codon-aware alignment + trim ------------------------------
if [[ "${FORCE}" == "1" ]] || [[ ! -f "${WORK}/step8b_aligned_trimmed.fasta" ]]; then
    echo "[Step8b:align] start=$(date -u --iso-8601=seconds)"
    if [[ -d "${NEXTCLADE_DATASET}" ]] && [[ -f "${NEXTCLADE_DATASET}/reference.fasta" ]]; then
        nextclade run \
            --input-dataset "${NEXTCLADE_DATASET}" \
            --output-fasta "${WORK}/step8b_nextclade_aligned.fasta" \
            --output-tsv "${WORK}/step8b_nextclade.tsv" \
            --jobs "${THREADS}" \
            "${WORK}/step8b_haplotypes_with_reference.fasta"
        python "${SCRIPT_DIR}/trim_align_step8b_nuc.py" \
            --alignment "${WORK}/step8b_nextclade_aligned.fasta" \
            --output-dir "${WORK}"
    else
        echo "[Step8b:align] nextclade dataset missing -> MAFFT fallback"
        mafft --thread "${THREADS}" --retree 1 --maxiterate 0 \
            "${WORK}/step8b_haplotypes_with_reference.fasta" \
            > "${WORK}/step8b_aligned_trimmed.fasta"
    fi
    echo "[Step8b:align] end=$(date -u --iso-8601=seconds)"
else
    echo "[Step8b:align] skip (aligned_trimmed.fasta exists; FORCE=1 to rerun)"
fi

# ---- Stage 4a: IQ-TREE2 ML tree only (no bootstrap) ---------------------
# Split from UFBoot so each job submission leaves a usable artifact (the ML
# tree) even if the worker is killed; the bootstrap stage then starts from
# the saved ML tree instead of re-searching for ~5 h.
# Skipped when the full run's ML tree already exists (step8b_full_tree.treefile
# is written by stage 4b before bootstrap).
if [[ "${FORCE}" == "1" ]] || \
   [[ ! -f "${WORK}/step8b_ml_tree.iqtree" && ! -f "${WORK}/step8b_full_tree.treefile" ]]; then
    echo "[Step8b:iqtree_ml] start=$(date -u --iso-8601=seconds)"
    iqtree -s "${WORK}/step8b_aligned_trimmed.fasta" \
        -m MFP \
        --threads "${THREADS}" \
        --prefix "${WORK}/step8b_ml_tree"
    echo "[Step8b:iqtree_ml] end=$(date -u --iso-8601=seconds)"
else
    echo "[Step8b:iqtree_ml] skip (ML tree already available)"
fi

# ---- Stage 4b: UFBoot + SH-aLRT on the saved ML tree --------------------
# Marker is the .contree (written only when UFBoot completes), NOT the
# .treefile (written before bootstrap). A re-submit mid-bootstrap re-enters
# IQ-TREE2, which resumes from the .ckp.gz checkpoint automatically.
run_or_skip iqtree_ufboot "${WORK}/step8b_full_tree.contree" \
    iqtree -s "${WORK}/step8b_aligned_trimmed.fasta" \
        -m MFP -B 1000 --alrt 1000 \
        -t "${WORK}/step8b_ml_tree.treefile" \
        --threads "${THREADS}" \
        --prefix "${WORK}/step8b_full_tree"

# ---- Stage 5: tree QC --------------------------------------------------
run_or_skip tree_qc "${WORK}/step8b_tree_analysis_report.json" \
    python "${SCRIPT_DIR}/qc_step8b_tree.py" \
        --tree "${WORK}/step8b_full_tree.treefile" \
        --haplotype-summary "${WORK}/step8b_haplotype_summary.tsv" \
        --output-dir "${WORK}"

# ---- Stage 6: recombination screening (3SEQ, single-threaded) ----------
run_or_skip recomb_scan "${WORK}/step8b_recombination_report.json" \
    python "${SCRIPT_DIR}/recomb_scan_step8b_nuc.py" \
        --haplotype-summary "${WORK}/step8b_haplotype_summary.tsv" \
        --alignment "${WORK}/step8b_aligned_trimmed.fasta" \
        --work-dir "${WORK}"

# ---- Stage 7: TreeTime time calibration ---------------------------------
run_or_skip treetime "${WORK}/step8b_treetime_report.json" \
    python "${SCRIPT_DIR}/treetime_step8b_nuc.py" \
        --tree "${WORK}/step8b_full_tree.treefile" \
        --haplotype-summary "${WORK}/step8b_haplotype_summary.tsv" \
        --alignment "${WORK}/step8b_aligned_trimmed.fasta" \
        --work-dir "${WORK}"

# ---- Stage 8: annotation & visualization --------------------------------
run_or_skip annotate "${WORK}/step8b_annotation_report.json" \
    python "${SCRIPT_DIR}/annotate_step8b_nuc.py" \
        --tree "${WORK}/step8b_full_tree.treefile" \
        --haplotype-summary "${WORK}/step8b_haplotype_summary.tsv" \
        --recombination-report "${WORK}/step8b_recombination_report.json" \
        --output-dir "${WORK}"

# ---- Stage 9: summary ----------------------------------------------------
python - "${WORK}" <<'PY'
import json
import sys
from pathlib import Path
work = Path(sys.argv[1])
parts = ["step8b_extraction_report.json", "step8b_nuc_qc_report.json", "step8b_trim_report.json",
         "step8b_tree_analysis_report.json", "step8b_recombination_report.json",
         "step8b_treetime_report.json", "step8b_annotation_report.json"]
summary = {}
for name in parts:
    path = work / name
    if path.exists():
        summary[name.replace("step8b_", "").replace(".json", "")] = json.loads(path.read_text())
    else:
        summary[name.replace("step8b_", "").replace(".json", "")] = {"missing": True}
(work / "step8b_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("[Step8b:summary] wrote", work / "step8b_summary.json")
PY

echo "[Step8b] done=$(date -u --iso-8601=seconds) log=${LOG}"
