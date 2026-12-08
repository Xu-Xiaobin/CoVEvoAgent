# Amendment 2026-09-14 — two frozen assets changed by the G31 citation fix, and why the predictions are unaffected

`MANIFEST.sha256` no longer verified for two of the hashed *scoring inputs*. This note records what
changed, why, and the evidence that the frozen scores cannot be affected. It is an amendment, not a
re-freeze: `frozen_predictions_v2.json` itself is untouched (original canonical payload hash
`7636e3358475d65da1037008a31d8e17d6ff7ff5c4004204c65638fe9ce0d5b8`; after the 2026-12-08
path-only re-sign, `56d3a719cc1ad8a924d2ae36c79e4e91937ba794e9b0049aa7cf2945c854d025`).

## What changed

| asset | frozen hash (2026-09-14 11:37) | current hash | cause |
|---|---|---|---|
| `esm_ft/data/dms/Starr_LYCoV1404_escape_long_format_data_v2.csv` | `06cfef85c5bc…` | `3724d6a73058…` | G31 audit correction: `pubmed_id` `36644697` → **`36399443`** (the old value pointed at a wind-energy / pronghorn-migration paper) |
| `esm_ft/esm_rbd_dapt/prepared/dms_v3/dms_v3_train.tsv` | `58822852b130…` | `3e24b148fe99…` | propagation of the same citation fix into the derived table |

Both changes were made by the G31 information-chain audit (report §22.3) on the same day **after** the
pre-registration was frozen.

## Why the frozen predictions are unaffected (evidence, not assertion)

1. **The scoring path never reads a citation column.** `scripts/score_fitness_mutations.py:site_priors()`
   consumes only `position`, `is_key_escape_site`, `site_total_escape`, `site_max_escape`; a grep of the
   scoring code for `pubmed` returns no read (only the R9a docstring/note, fixed below).
2. **Row counts are unchanged.** The escape table still holds **6,262** rows — the count on which the
   frozen scoring was built (goal §4.7).
3. **The one place `pubmed_id` is *named* in a decision context does not use it.** `r9a_prepare_dms_cutoff.py`
   filters on `target` and `assay_name`; `pubmed_id` appears in its docstring and in a hard-coded manifest
   note only. So R9a's publication-date truncation is unaffected. That stale note (`36644697`) has now been
   corrected in the script so future manifests quote the right identifier.
4. Therefore the changed bytes are confined to a bibliographic column and a corresponding column in a
   derived table; no score, prior or candidate can move.

**Residual, stated honestly:** a full re-scoring reproduction (recomputing PLLR and the v3 heads with the
current files and diffing against `g16/scores.tsv`) needs the model pass and was **not** run here. The
argument above is structural (which fields are read, which rows exist) rather than numerical.

## Manifest handling

The two lines now carry the current hashes plus an inline pointer to this amendment, and the payload line
is labelled as a **canonical-view hash, not a file hash** (that mislabelling had produced a recurring
false "stale" reading). `evaluate_prereg_v2.py` remains deliberately unpinned (see the manifest NOTE): the
pre-registration freezes the prediction, not the code.
