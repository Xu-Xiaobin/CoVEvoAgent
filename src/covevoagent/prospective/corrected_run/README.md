# Corrected-label re-runs (2026-09-15)

Re-runs of every window-side analysis on corrected substitution labels (report §31.1 / §32).
`COMPARISON.md` carries the published-vs-corrected table and the method; this note covers how to
reproduce the run, because the bulky inputs and outputs are regenerable and are **not** committed
(`*.tsv` is gitignored repo-wide; `data/` and the local `prereg_v2/` copy are ignored here).

## Reproduce

```bash
cd "${COVEVOAGENT_ROOT:-.}"
# 1. corrected tokens for both corpora, each from its own Nextclade S alignment
python agent/prospective_leg/corrected_run/scripts/rebuild_tokens_both.py
# 2. corrected manifests in the deployed column format (full export + first-pass batch)
python agent/prospective_leg/corrected_run/scripts/build_manifests_corrected.py
# 3. scores through the deployed scorer (same frozen assets as every published number)
conda run -n esm_rbd_dapt python esm_ft/esm_rbd_dapt/scripts/g16_surveillance_loop.py score \
  --manifest agent/prospective_leg/corrected_run/g16/batch_manifest.tsv \
  --outdir   agent/prospective_leg/corrected_run/g16
conda run -n esm_rbd_dapt python esm_ft/esm_rbd_dapt/scripts/g16_surveillance_loop.py score \
  --manifest agent/prospective_leg/corrected_run/full_export/g16/batch_manifest.tsv \
  --outdir   agent/prospective_leg/corrected_run/full_export/g16
# 4. the four analyses (byte-identical logic, input paths redirected — see the header of each copy)
python agent/prospective_leg/corrected_run/scripts/g28_future_genotype.py
python agent/prospective_leg/corrected_run/scripts/g30_stratification.py
python agent/prospective_leg/corrected_run/scripts/g29b_mutation_forecast.py
python agent/prospective_leg/corrected_run/scripts/g29_quarter_sensitivity.py
# §29 metrics take CLI paths instead of redirects:
python agent/prospective_leg/full_export/scripts/prospective_metrics_full.py \
  --leg-dir agent/prospective_leg/corrected_run/full_export \
  --g16-dir agent/prospective_leg/corrected_run/full_export/g16 \
  --out-dir agent/prospective_leg/corrected_run/out_metrics
```

## Regenerable inputs used (not committed)

- `agent/prospective_leg/data/nextclade_out/nextclade.cds_translation.S.fasta` (first-pass alignment)
- `agent/prospective_leg/full_export/data/nextclade_out/nextclade.cds_translation.S.fasta` (full export)
- the two original manifests (`agent/prospective_leg/{g16,full_export/g16}/batch_manifest.tsv`)
- `agent/prospective_leg/{data/metadata_g16.tsv,g16/…}` (strain→accession bridge; copied to `data/`)
- `agent/prospective_leg/prereg_v2/frozen_predictions_v2.json` (z-references; copied to `prereg_v2/`)
