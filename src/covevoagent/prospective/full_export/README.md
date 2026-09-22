# Full-depth prospective leg — the complete GISAID export (2025-07-10 → 2026-09-01)

This directory holds the **full-depth** counterpart of the first-pass prospective leg
(`../README.md`, report §12 / paper R8). The first pass was capped by GISAID's
"Input for the Augur pipeline" download (~10K sequences); the two uploads below are the
**complete** selection, so the frozen-model test can be re-run on **149,748** sequences
instead of 3,145.

## 1. What the two ZIPs are (compliance check, 2026-09-14)

| item | value |
|---|---|
| files | `agent/GISAID_2024-09_2025-09.zip` (33 FASTA + 4 helper scripts, 9.25 GB unpacked), `agent/GISAID_2025-09_2026-09.zip` (12 FASTA, 3.30 GB unpacked) |
| unpacked to | `agent/gisaid_full/` (12 GB) |
| export | GISAID EpiCoV → **Nucleotide Sequences (FASTA)** |
| filters | **Complete** (>29,000 nt) + **Collection date complete** (`set_window.sh`; "Low coverage excluded" was NOT applied) |
| chunking | greedy per-window download, each window chosen to stay ≤10,000 records (`run_one_batch.sh`), then verified against GISAID's own Total (`verify_all.sh`) |
| downloaded | 2026-09-13 14:21 → 2026-09-14 05:25 (database state of 2026-09-13/14) |
| header format | `>hCoV-19/<Country>/<Strain>|<EPI_ISL>|<YYYY-MM-DD>` — **3 fields on every record** |

Independent QC (this leg, `agent/gisaid_full/_qc/`, 45 files, full scan):

| metric | value | verdict |
|---|---|---|
| records | **416,178** (45 chunks, contiguous 2024-09-01 → 2026-09-01) | ✅ |
| malformed headers / invalid EPI_ISL | **0 / 0** | ✅ |
| days with zero records | **0 / 731** | ✅ no gaps |
| unique accessions | 414,898 (1,280 duplicates, all at the 2025-09-01 junction) | ⚠ handled by dedupe |
| genome length | min 28,832 / mean 29,700 / max 59,523 nt | ✅ |
| genomes <29,000 nt | 2 | ✅ negligible |
| records >40,000 nt | 24 (all ~59.5 kb, i.e. doubled genomes, **all collected in 2024**) | ⚠ Nextclade QC-excludes them |
| ambiguous bases | 1.585% of 12.36 G bases; **91.5%** of records have ≤10% N over the S-gene window, 58.7% have zero N there | ✅ |
| collection dates | 762 distinct days; 1 unpadded (`2024-9-7`), **70 month-only** (`2026-03`, `2026-05` …) | ⚠ normalised by `merge_dedupe.py` |
| **window ≥ 2025-07-10** | **149,748** (after dedupe and removing 70 undated-to-the-day records) | ✅ **47.6× the first pass** |

**Verdict: the exports satisfy the prospective leg's requirements.** Everything the
endpoint needs (whole genomes, exact collection date, stable EPI_ISL) is in the FASTA
header, and the frozen checkpoints + G11 candidate table are unchanged, so no other
input is missing.

### What this export cannot do
`Nucleotide Sequences (FASTA)` carries no metadata table, so three things the first-pass
Augur package had are **absent and unrecoverable from FASTA**:

| missing column | consequence |
|---|---|
| `date_submitted` | the G29 "availability by submission date" accounting cannot be recomputed on this batch; the primary endpoint uses collection dates and is unaffected |
| `host` | non-human records cannot be filtered out (GISAID EpiCoV is overwhelmingly human; expected effect ≪0.1%) |
| `pangolin_lineage`, `GISAID_clade`, `length`, lab/age/sex | recovered instead from **Nextclade** (`Nextclade_pango`, `clade`) and from the FASTA itself |

## 2. What is in the window, and what is not

```
416,178 records seen
  − 1,280 duplicates (2025-09-01 appears in both ZIPs' boundary chunks)
  = 414,898 unique
      ├─ 265,080 collected 2024-09-01 → 2025-07-09  → BEFORE the prospective window
      │                                               (the window starts where the weekly-frequency
      │                                                series' coverage ends, 2025-07-07; these records
      │                                                are NOT in the DAPT training split, whose last
      │                                                collection date is 2022-12-31 — they are simply
      │                                                not outcomes and not new)
      └─ 149,748 collected 2025-07-10 → 2026-09-01  → THE PROSPECTIVE WINDOW
```

Monthly volume inside the window (kept records): 2025-07 14,176 · 08 26,294 · 09 27,948 ·
10 17,713 · 11 10,840 · 12 11,231 · 2026-01 11,346 · 02 9,372 · 03 7,266 · 04 3,848 ·
05 2,525 · 06 2,737 · 07 2,672 · 08 1,773 · 09 7.

Two consequences to state wherever these numbers are used:

1. **The last ~2 months are right-censored by submission lag.** The export is a snapshot of
   2026-09-13, so sequences collected in July/August 2026 are still arriving (August 2026 has
   1,773 records across 23 days where September 2025 has ~930/day). The 2026-05-22 metadata
   snapshot in `esm_ft/data/` shows the same months far thinner (2026-04: 1,002 rows then vs
   3,848 now), i.e. the recent months are back-filled for months after collection.
2. **The window is month-unbalanced** (2025-09 → 2026-01 alone is 56% of it), so a
   whole-window frequency ≥1% is dominated by late-2025. Per-quarter / month-balanced
   sensitivity belongs next to the headline number (the G30 sub-window machinery already
   does this).

## 3. What this batch is *not*

`prereg_v2` (G27) is unaffected and **remains blocked**:

- its **primary outcome window is collection 2026-09-12 → 2027-03-31**, which does not exist
  yet (this export's last collection date is 2026-09-01; 2026-09 has 7 records). The
  pre-registered minimum is ≥500 evaluable sequences in that window → still 0.
- its frozen payload's strata (552 / 89) and φ ≥ 0.9 blocks were derived from the **3,145-sequence**
  first-pass window, and L4 forbids post-hoc redefinition, so the full-depth batch cannot be
  substituted for the frozen pre-registration window either.
- what the full-depth batch *does* enable is the evaluator's `--label rehearsal` and
  `--label rehearsal_split` modes at 47.6× the power — a check of how much the frozen strata
  were sampling-limited.

## 4. Pipeline (verified)

```bash
cd "${COVEVOAGENT_ROOT:-.}"/src/covevoagent/prospective/full_export
# 1) merge 45 chunks + dedupe by EPI_ISL + header-derived metadata + window filter
python scripts/merge_dedupe.py --min-date 2025-07-10      # ~2.6 min, done
# 2-5) nextclade → manifest → G16 score/rank → metrics   (ACP, one-shot, resumable)
bash scripts/run_full_export_acp.sh
```

Artifacts: `data/window_ge20250710.fasta` (4.45 GB, 149,748 records),
`data/metadata_from_headers.tsv`, `data/merge_report.json`, then `g16/` and
`prospective_metrics.json` / `prospective_report.md` on completion.

### Validation performed before the full run
- `build_manifest_full.py` on the **first-pass** inputs reproduces the frozen manifest
  **bit-identically**: 8,949 rows kept, 1,039 dropped for RBD X > 10%, identical md5 over
  (sequence_id, collection_date, mutations).
- `prospective_metrics_full.py` on the **first-pass** inputs reproduces the published
  `prospective_metrics.json` **exactly** (every key equal) — so the full-depth numbers will be
  comparable to report §12 rather than a different computation.
- The header→metadata join path was exercised end to end on a 2,000-record slice:
  1,841 kept (92.0%), 159 dropped (RBD X > 10%), lineage/clade filled from Nextclade.
- **The exact command lines in `run_full_export_acp.sh` were smoke-tested end to end** on a
  60-sequence manifest (92 unique mutations): `score` 100 s (42 s raw+DAPT PLLR, 20 s v3 — i.e.
  ≈0.7 s/mutation, so the full window's few-hundred mutations cost minutes), `rank` seconds,
  `metrics` seconds. All paths in the script resolve and `nextclade 3.23.0` is on the
  `esm_rbd_dapt` PATH.
- `nextclade run` timing: 2,000 genomes in 24.4 s at `-j 32` → ≈30 min for the full window
  (set `NC_JOBS` to widen it). Expected total ≈45 min (Nextclade 30 + manifest ~5 + score ~7).

### Relation to the published R8 numbers
The window definition, the 552-mutation G11 candidate cohort and the frozen checkpoints are
unchanged; only the sequence set changes (a tool-capped 10K sample → the complete export).
Report both: the thin-sample numbers stay as the pre-registered/first-pass result, the
full-depth numbers become the headline, and the agreement (or not) between them is itself the
robustness statement about the sample cap.

## 5. Closing G27 later (so the next export request is unambiguous)

The future primary evaluation needs a manifest whose records fall inside **2026-09-12 →
2027-03-31**; the pre-registration side comes from the frozen payload, not from the batch.
So when that data exists, the same FASTA-only menu is sufficient — no Augur package is needed:

```bash
# separate out-dir so the window run above is not clobbered
python scripts/merge_dedupe.py --min-date 2026-09-12 --out-dir data_outcome \
    --fasta-name outcome_ge20260912.fasta
nextclade run --input-dataset ../data/nextclade_dataset --output-all data_outcome/nextclade_out \
    -j 32 data_outcome/outcome_ge20260912.fasta
python scripts/build_manifest_full.py \
    --nextclade-s data_outcome/nextclade_out/nextclade.cds_translation.S.fasta \
    --nextclade-tsv data_outcome/nextclade_out/nextclade.tsv \
    --metadata data_outcome/metadata_from_headers.tsv \
    --out g16_outcome/batch_manifest.tsv
python ../prereg_v2/evaluate_prereg_v2.py --manifest g16_outcome/batch_manifest.tsv \
    --label primary --outdir ../prereg_v2/eval
```

`evaluate_prereg_v2.py` verifies the payload hash, refuses to run on tampering, and reports
`evaluable: false` (stop-loss L3) while the window holds fewer than the pre-registered 500
evaluable sequences — as it does today (`eval/evaluation_primary.json`, 0 sequences).

## 6. The stop-gain crash, and the fix (2026-09-14, first ACP submission)

**Symptom.** The first ACP submission died in `score` after Nextclade had already finished:

```
File ".../g16_surveillance_loop.py", line 244, in pllr_batch
    out[name].append(float((lp[k, t, aa2id[mut]] - lp[k, t, aa2id[wt]]).item()))
KeyError: '*'
```

**Cause.** Three records of the 131,381 in the manifest carry a **stop-gain** substitution
(`L387*`, `P527*`, `Q414*` — one record each, 0.002%). `read_manifest_mutations` accepts any
token of the form `<AA><pos><AA>`, so `*` reached the PLLR head's `aa2id` lookup, which only
contains the 20 standard residues. Nothing was wasted beyond the score attempt: the expensive
Nextclade step had already been written to disk.

**Fix, at two layers.**
1. **Data (the real fix).** `build_manifest_full.py` — and, for consistency, the first-pass
   `scripts/build_manifest.py` — now skip substitutions whose residue is outside the 20
   standard amino acids, count them in `ingest_report.json`
   (`dropped.nonstandard_substitution`, with the exact tokens listed), and exclude them from
   `n_substitutions`. A stop-gain is a truncation, not a substitution, and neither the PLLR head
   nor the v3 heads can score it.
2. **Code (defence).** `g16_surveillance_loop.read_manifest_mutations` skips non-standard tokens
   and prints a warning with the examples, so a future batch cannot kill a 45-minute run at
   minute 40. The guard is at the crash site, not in the scoring heads.

**No-op proofs (run before touching the shared script).**
- Every manifest scored before today is 20-AA clean: first pass 8,949 · `w2021H2a` 1,022 ·
  `w2022H1a` 930 · `w2022H2a` 1,379 · `w2023H1a` 1,375 · smoke 3. Only the new full export had
  `*`.
- With the guard, the first-pass manifest still yields **389** unique mutations — exactly the
  published score set.
- Re-running the patched first-pass builder reproduces the frozen manifest **byte-identically**
  (md5 `686de07ce94fc2e10634825dbbb93108`), and its sha256 still equals the value pinned in
  `prereg_v2/MANIFEST.sha256` (`58cd5aae…`) — so the G27 rehearsal anchor is untouched.

**Manifest diff after the rebuild.** 131,381 rows → 131,381 rows (same ids, same order); exactly
**3 rows** differ, each losing exactly one stop-gain token with `n_substitutions` decremented by
one; every other column (date, lineage, clade, QC status, `rbd_sequence`) identical. Unique
mutations 1,060 → **1,057**.

**Post-fix smoke test on the real manifest** (temporary outdir, so the run directory stays clean):
`score --limit 60` → 100 s, no skip warning; `rank` against all 131,381 rows → 36 s,
`n_sequences` read correctly. The chain therefore resumes at `score`.

**Run state.** Nextclade (149,748 genomes) ✔ · RBD manifest ✔ (131,381 kept; 18,366 dropped for
RBD X > 10% = 12.3%, vs 10.4% in the first pass) · score/rank/metrics pending the resubmission,
which skips straight to `score` (~1,057 mutations ≈ 16 min).
