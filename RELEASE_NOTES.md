# Release notes — 2026-12-07

This release updates the **code repository**: it adds the CoVEvo checkpoint directory,
updates the model documentation, and removes the manuscript from the public tree. **The
manuscript is not hosted here**; it is submitted separately. The model layer was renamed to the
CoVEvo names (see below); model definitions are unchanged and no experiment was re-run.

## Added

- `models/checkpoints/covevo_c1300/` — the primary CoVEvo checkpoint directory
  (ESM2 config, tokenizer, adapter config, model card). Weights remain in the deposit.

## Changed

- `README.md` — scope changed to a code release; model table, large-file table,
  repository layout and citation block updated; the manuscript section removed.
  Figure-related material is no longer part of the code release.
- `models/checkpoints/covevo_prior_c800/` — removed from the GitHub tree; the
  historical CoVEvo-prior checkpoint is kept only in the v1.0.0 deposit.
- `CITATION.cff` — abstract updated to the CoVEvo checkpoint-1300 model.
- `docs/MODELS.md`, `docs/USAGE.md`, `docs/INSTALL.md`,
  `docs/USAGE.md` — formal-model
  path, sizes and hashes updated to `covevo_c1300`; checkpoint-800 material
  retained as the CoVEvo-prior/v1.0 record.
- `.gitignore` — manuscript-specific exceptions removed.
- The manuscript package and its superseded versions were moved out of this
  repository (not deleted).

## Model artifacts and Zenodo

| Item | v1.0.0 (published) | v1.1.0 (published) |
|---|---|---|
| Checkpoint | `covevo_prior_c800` (CoVEvo-prior) | `covevo_c1300` (CoVEvo) |
| Adapter SHA-256 | `db3da822…` | `668bfe91…` |
| Head bytes / SHA-256 | 63,317,560 / `a3283d45…` | 63,318,712 / `b2a6563c…` |
| Data files, DAPT, CoVEvo-escape | — | unchanged |

Here `v1.0.0` / `v1.1.0` are **Zenodo deposit versions**, not model versions.
`10.5281/zenodo.22893830` is the version DOI of v1.0.0; `10.5281/zenodo.24934326`
is the version DOI of v1.1.0 (published 2026-12-07). A version DOI does not follow
updates: `22893830` still resolves to v1.0.0. The **concept DOI
`10.5281/zenodo.22893829`** always resolves to the newest version.

## Model-layer rename (2026-12-07)

The model layer now uses the CoVEvo names throughout. Renamed:

- modules `dms_sft_v3.py` → `covevo.py`, `dms_sft_v4.py` → `covevo_escape.py`;
- classes `MutationEffectEncoder` → `CoVEvoEncoder`, `MutationEffectEncoderV4` →
  `CoVEvoEscapeEncoder`, `V4Dataset`/`V4Collator` → `CoVEvoEscapeDataset`/`CoVEvoEscapeCollator`;
- configs `sft_v3_*.yaml` → `covevo_*.yaml`, `sft_v4_escape_*.yaml` → `covevo_escape_*.yaml`;
  the config block `v3:` is now `covevo:`;
- checkpoint directories → `covevo_c1300/`, `covevo_escape_stageC/`; `covevo_prior_c800/` was
  removed from the tree and is kept only in the v1.0.0 deposit;
- head bundles → `covevo_head.pt`, `covevo_escape_head.pt` (`HEAD_COVEVO`, `HEAD_COVEVO_ESCAPE`);
- CLI entry points `train/eval_dms_sft_*` → `train_covevo`, `eval_covevo`, `eval_covevo_escape`;
- `--escape-channel v3|v4:<target>` → `covevo|covevo-escape:<target>`.

**Deliberately not renamed:** DMS split paths (`data/prepared/dms_v3/`), frozen result columns
(`v3_composite`, `v3_fitness`, `v3_escape`), experiment identifiers (`C3v3`, `prereg_v3`), and the
prediction/JSON filenames that existing artifacts and figure provenance depend on. These are data,
not model names. The v1.0.0 record keeps its original names (for example `sft_v3_muteffect_c800/` and `dms_sft_v3_head.pt`).

## Packaging fixes applied on 2026-12-07 (v1.1 deposit)

- `MANIFEST.tsv` uses `COVEVOAGENT_HEADS` in its header and both head rows.
- `CHECKSUMS.sha256` (nine clone-root files) and `CHECKSUMS.heads.sha256` (two heads)
  were generated and verified.
- `adapter_config.json` was normalized to `base_model_name_or_path:
  facebook/esm2_t33_650M_UR50D`; new bytes/hash 1,060 /
  `327c5836111349f8a14f6a63bcd77a074d7ef8693e713af42aaf319348c6e44d`. Weights and
  verification results are unchanged.

## Not changed

- No model definition, configuration value or test change; no training, evaluation or audit
  re-run. The rename is a namespace change, not a behavioural change.
- No data file change.

## Repository checks (2026-12-08)

- **187 of 187** modules under `src/covevoagent/` import cleanly with the release dependencies
  installed. Import-time side effects were removed from executable entry points, and sibling-module
  imports were changed to package imports.
- `tests/test_release_checks.py` adds four self-contained checks: all 20 configs load without absolute
  paths; the shipped prepared-data hashes verify; local Markdown links resolve; CITATION/README point at
  the published v1.1.0 Zenodo deposit. `python -m pytest -q tests` passes.
- Non-frozen provenance paths under `src/covevoagent/prospective/` were rewritten relative to the
  release root. Frozen pre-registration payloads and their manifests retain author-host paths because
  changing those bytes would invalidate the registered payload hash.
- Historical analysis scripts now read outputs through `paths.output_dir()`/`paths.data_dir()`; the
  legacy checkpoint-800 serology script requires `COVEVOAGENT_LEGACY_C800_CHECKPOINT`.

## Testing status

- **187 of 187** modules under `src/covevoagent/` import cleanly when the release dependencies are
  installed. The earlier import-loop failures came from a self-test that replaced `numpy`/`torch` in
  `sys.modules` without restoring them, sibling imports that assumed the script directory was on
  `sys.path`, and executable entry points that ran at import; those are fixed or guarded.
- All **20** released YAML configs resolve, with no legacy absolute paths.
- The v1.1 package reproduces the manuscript's binding, expression and escape values (binding
  0.7346/0.6770/0.5847; expression 0.7208/0.7359/0.5561; escape 0.2245/0.1528/0.1199).

**Not executed here:** training, the reporting agent against a live LLM, and the phylogeny steps.

## Known blockers

None for this release.

## Verification

- `MANIFEST.tsv` and both `CHECKSUMS` files in the v1.1 package verify against the
  published record (record `24934326`).
- The v1.1 model package reproduces the paper's 4a/4b values; the numbers are summarised above.
- The released code was verified when it was packaged: 187 of 187 modules import
  cleanly, all 20 YAML configs resolve with no legacy absolute paths, and the compact
  paired-encoder artifact reloads into `CoVEvoEncoder`; details are summarised above.
