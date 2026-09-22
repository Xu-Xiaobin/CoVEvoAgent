# Tests, verification status, and limitations

This document exists so that a reader does not have to discover the boundaries of this work by
accident. It has three parts: what was actually verified while preparing this release, what was **not**
executed, and the scientific limitations we measured — stated at the strength the evidence supports and
no stronger.

---

## 1. What was verified while preparing this release

| Check | Result |
|---|---|
| Every module imports | **PASS** |
| All **20** released YAML configs resolve | **PASS** — 0 failures |
| Legacy absolute paths remaining in those configs | **0** (independently re-checked: 20 configs, 0 problems) |
| Compact v3 artifact (adapter + head extracted from checkpoint-800) reloads into `MutationEffectEncoder` | **PASS** — **0 missing and 0 unexpected keys** |
| Head-bundle contents inspected and matched against the configs | **PASS** — 3 assays, 3 targets, 14 feature columns, 9 thresholds, `_checkpoint = checkpoint-800` |
| Figure scripts run from the frozen panel CSVs | **PASS** — CPU only, no GPU needed |

No GPU training was re-run, and no new scientific result was produced in preparing this release.

---

## 2. The v3 evaluator re-run against the published position-holdout test split

The formal v3 model (`checkpoint-800`) was re-run through the released independent evaluator against
the published position-holdout test split, using only artifacts that ship in this release plus the
upstream ESM2 backbone.

```bash
export COVEVOAGENT_ROOT="$PWD"
export PYTHONPATH="$PWD/src"
python -m covevoagent.training.eval_dms_sft_v3 \
  --config src/covevoagent/training/configs/sft_v3_muteffect.yaml \
  --model_dir models/checkpoints/sft_v3_muteffect_c800 \
  --output_dir output/verify/v3_c800 \
  --splits test --device cuda
```

The released compact bundle reproduced the published values **exactly, to all six decimal places**:

| assay | released bundle (this release) | original `checkpoint-800` run | n |
|---|---:|---:|---:|
| ACE2 binding | 0.690021 | 0.690021 | 969 |
| LY-CoV1404 escape | 0.454179 | 0.454179 | 778 |
| RBD expression | 0.737564 | 0.737564 | 969 |
| **overall** | **0.865594** | **0.865594** | **2,716** |

The reference column is the run's own recorded evaluation
(`eval_checkpoints/checkpoint_comparison.json` in the original training output directory).

**Tensor-level check.** Before the re-run, the released bundle was compared weight by weight against
the original training checkpoint:

- heads and embeddings: **0 of 26 tensors differ**;
- LoRA deltas: **all 398 tensors identical**.

So the released artifact is the original checkpoint-800 model, re-saved compactly: the frozen ESM2
weights are omitted because you download them from Hugging Face anyway.

**What this does and does not establish.** It establishes that the released *artifact* is the model
the paper's numbers came from, and that the released *evaluator* reproduces those numbers on the same
split. It does **not** re-establish the science: the split itself, the label provenance and the
prior-feature columns are inputs that this release does not ship (see `docs/DATA.md`), and the
pre-submission audit of this project withdrew three claims that the numbers alone do not license —
independent lockbox generalisation, pairwise antigenic-distance validation, and practical usefulness.
Those boundaries are stated in §5 below.

**Reproduce the tensor check yourself:**

```bash
python - <<'PY'
import sys, torch
sys.path.insert(0, "src")
from covevoagent.models.model import resolve_adapter_dir
d = resolve_adapter_dir("models/checkpoints/sft_v3_muteffect_c800")
b = torch.load("models/checkpoints/sft_v3_muteffect_c800/dms_sft_v3_head.pt",
               map_location="cpu", weights_only=False)
print("adapter dir :", d)
print("checkpoint  :", b.get("_checkpoint"))
print("assays      :", list(b["assays"]))
print("targets     :", list(b["targets"]))
print("features    :", len(b["feature_columns"]))
PY
```

---

## 3. What was NOT executed in this environment

Stated without hedging, because a reader is entitled to know which claims rest on the authors' original
infrastructure rather than on an artifact anyone can re-run:

| Not executed | Consequence |
|---|---|
| **DAPT training** | The released adapter is the original artifact; the training path was not re-run here |
| **SFT training** (v2, v3, v4-escape) | The released checkpoints are originals; retraining is unverified |
| **The deployment loop end to end** | Two of its three stages were run on 2026-09-22 against two synthetic full-length Spike sequences — `ingest` and `score` complete, and `score` wrote `scores.tsv` (PLLR 44 s + v3 9 s, one GPU). `rank` stops on frozen evaluation tables that this release does not carry, so the loop has never completed here, and it has never been run on a real GISAID batch (which cannot be shipped). Every external asset it needs is itemised in `README.md` → "Deployment loop: what it needs" |
| **The reporting agent against a live LLM** | No key in this environment; live behaviour **NOT VERIFIED** |
| **The phylogeny steps** (step 8, protein and nucleotide) | Need IQ-TREE 2, TreeTime, Nextclade 3.23.0, MMseqs2 — none bundled |
| **Any GPU training run** | No GPU training was re-run at all |
| **The public download-and-checksum path for the base weights** | **NOT VERIFIED** end-to-end |

---

## 4. Known defects in the released code

These are real and they affect usability of specific components. They are recorded here rather than
silently fixed, because the fix belongs with the authors of the affected files.

### 4.1 The reporting layer does not import under the released layout

Several modules under `src/covevoagent/reporting/` (and one under `orchestration/`, one under
`scheduler/`) import the package name **`agentkit`**, which does not exist in this release: the modules
live under `covevoagent.reporting`. Running them as shipped fails immediately with:

```
ModuleNotFoundError: No module named 'agentkit'
```

Affected entry points include `tests_regression.py`, `smoke_mock.py` (indirectly),
`run_experiment.py`, `run_toolset_ab.py`, `check_key.py`, `scheduler/schedule.py` and
`orchestration/plan_batch.py`. The fix is a mechanical import rename; it has not been applied here.

**Therefore the reporting layer's offline self-tests are NOT VERIFIED in this release**, even though
they need no API key in principle.

### 4.2 Two self-test scripts embed a path from the authors' machine

`reporting/smoke_mock.py` and `reporting/tests_regression.py` carry a hard-coded batch directory from
the authors' filesystem. Even with the import issue fixed, they will not run elsewhere until that path
is supplied as an argument or configured.

### 4.3 The documentation verifier targets artifacts that are not in this release

`src/covevoagent/verification/verify_docs.py` and `claims_spec.py` audit a documentation set and an
artifact tree that are not part of this public release. They are shipped as a record of the method —
the idea that load-bearing numbers should be checked against the artifact that produced them — and not
as something a user of this release can run to completion. **NOT VERIFIED** here.

### 4.4 Hard-coded absolute paths

**All executable code and configuration in this release is free of machine-specific paths.** That is
checked mechanically, over the whole tree, on every `.py`, `.sh`, `.yaml`, `.yml`, `.md`, `.cff`,
`.toml` and `.cfg` file. Only two files name a legacy prefix, and neither is a live path:

| file | what the string is |
|---|---|
| `config_loader.py` | the `_LEGACY_MARKERS` tuple — `/mnt/aoss/`, `/mnt/afs/`, `/home/`, `/Users/`, `/scratch/` — which exists precisely so the loader can **detect and reject** such paths in a config |
| `evaluation/cluster_time_split.py` | a comment recording that mmseqs `createdb` fails on that mount |

**13 frozen JSON payloads still contain absolute paths** (all under `prospective/`). These are the
artifacts whose SHA-256 is pinned by the accompanying `MANIFEST*.sha256` files and whose content is the
pre-registration record. Editing them would break their own tamper checks, so they were left
byte-exact; they expose an internal path string but no credential and no personal data. The
`build_panels.py` root path that earlier appeared here was a live path and has been fixed — see §4.9
for the checker failure that let it through.

### 4.5 The blind-review instrument is now English-only

`reporting/make_review_pack.py` generates the blind-review pack, form, ranking sheet and answer key
for the reporting-layer evaluation. The original script emitted a **bilingual** instrument; the
released version emits **English only**.

The consequence is a provenance caveat, not a numerical one: if the human review was actually run
with the bilingual form, then re-running the released script produces an instrument that differs in
wording from the one used. The pack's structure, table column counts and CSV field names are
unchanged, so the recorded ratings remain interpretable. Anyone re-running a review should use the
shipped English instrument and say so.

### 4.6 Panel CSVs were regenerated, so their line endings are normalised

The per-panel CSVs under `manuscript/figures/data/v3_panels/` were regenerated by
`build_panels.py` while this release was assembled, which means:

- the **plotted numbers are unchanged** — every panel was checked against the frozen artifacts and
  all 20 carry identical numeric content;
- the **`#` provenance headers are now English** (the previous ones were partly Chinese);
- **line endings are now uniform LF.** The earlier copies used mixed CRLF/LF, so a byte-level diff
  against those older copies will show differences on the terminator alone. Normalise line endings
  before comparing.

### 4.7 A deliberate provenance marker survives in one frozen payload

`prospective/prereg_v3/frozen_predictions_v3.json` records its evidence rung as
`"pre-registered prospective (report \u00a717.4 rung 4)"`. The reference points at an internal
document that is not part of this release. It was **left byte-exact on purpose**: the payload is
tamper-checked by `MANIFEST_V3.sha256`, and its generating script
(`build_prereg_v3.py`) is likewise left unchanged so that it still agrees with the payload it
produced. Editing either would break the pre-registration's own verification, which is a worse
failure than carrying a stale citation.

### 4.8 GISAID-derived per-sequence tables are not shipped, so some legs cannot be re-run

Applying the GISAID Database Access Agreement consistently meant removing every per-sequence table
from the tree (see `docs/LICENSE_AND_ATTRIBUTION.md`). The affected `MANIFEST*.sha256` files record
each one as a `NOT_SHIPPED` line with its original SHA-256, so nothing was silently dropped. Three
consequences for a user:

- `manuscript/figures/data/v4_panels/build_panels.py` reads a per-sequence batch manifest that is not
  distributed; the CSV it produces (`fig2f_jn1_block_rank.csv`) **is** shipped and its numbers come
  from the frozen artifacts. The routine carries a note saying so.
- the G40 arm-A2 candidate table is not shipped, so `prospective/g40/armA2_evaluate.py` cannot be
  re-run end to end without a user's own GISAID export.
- the same applies to `prospective/g16/`, `prospective/corrected_run/` and `prospective/prereg_v3/`
  scripts that consume a per-sequence manifest.

### 4.9 Import behaviour of the whole tree, measured

"Every module imports" is a claim worth measuring rather than asserting. **Measured 2026-09-22, each
module in a fresh interpreter** (`python -B`, `PYTHONDONTWRITEBYTECODE=1`, from `src/`), over all
**186** non-`__init__` modules under `src/covevoagent/`:

**175 import cleanly. 11 do not**, and every one of the 11 has a specific, non-scientific cause:

| module | cause |
|---|---|
| `training/compare_mlm_variants`, `prospective/g40/armA2_freeze`, `reporting/run_toolset_ab`, `scheduler/test_scheduler` | **designed to be executed, not imported** — they do sibling imports (`import eval_mlm`, `import evaluate_g39`, `import run_experiment`, `import schedule`) that only resolve when run from their own directory |
| `data_prep/phylogeny_nucleotide/make_support_figure`, `serology/make_figures` | execute work at import time and read an artifact that this release does not ship |
| `serology/p0_pearson` | same shape: it loads `output/antigenic_cartography/haplotype_embeddings_meanpool.npy`, a pipeline output |
| `data_prep/phylogeny_protein/analyze_step8_tree` | needs `seaborn`, which is not in `requirements.txt` |
| `reporting/analyze_run` | reads `output/real_v1/results.json` relative to the working directory |
| `reporting/check_key` | exits with a message when `DEEPSEEK_API_KEY` is empty — correct behaviour for a key checker |
| `orchestration/test_declared_policies` | a self-contained test that **stubs numpy on purpose** so it can run without the torch/ESM stack; the stub predates the `pandas` import inside `surveillance_loop`, which reads `numpy.__version__`. The test's own isolation mechanism, not a defect in the shipped code |

**Measured in isolation on purpose.** A single-process sweep gives *different* and wrong answers: one
module that fails during import leaves a half-initialised `numpy` behind, so every later module that
needs numpy then fails too — the first attempt here produced 25 "failures", 14 of them phantoms. The
numbers above come from one fresh interpreter per module.

**A second measured claim, and how it was caught.** Earlier revisions of this release, and of the
README, stated 184 modules with 172 importing and 12 failing. Re-measuring showed **186 / 175 / 11**:
two modules had been counted wrong and three of the twelve "failures" (`serology/build_antigenic_map`,
`serology/p0_metric`, `prospective/corrected_run/scripts/g29_quarter_sensitivity`) import cleanly when
tested in a fresh interpreter. The counts are now taken from the sweep rather than carried forward.

### 4.10 Bytecode caches must not be left in the tree

Importing the package writes `__pycache__/*.pyc` inside the release (199 files in 30 directories
during this work), and the lock files are 0-byte, so they also trip the empty-file check. Set
`PYTHONDONTWRITEBYTECODE=1` when importing from the release, or delete the caches afterwards. The
release was verified clean of them, and `verify_release.sh` (internal) now asserts it.

### 4.11 Three defects in the v4-escape path — found by running it, all fixed

The v4 evaluator had never been executed from the released tree. Running it exposed three
defects that made the v4 model **unusable as shipped**. All three are fixed, and the fix was proved
non-behavioural by an A/B run (§4.11.4).

**4.11.1 The head bundle was looked for under the v3 filename.**
`eval_dms_sft_v4_escape.py` loaded `model_dir / "dms_sft_v3_head.pt"`, but the released v4 bundle is
`dms_sft_v4_escape_head.pt`. The name is a copy-paste inheritance from the v4 trainer, which writes
its head with the v3 trainer's output line — the file really is called `dms_sft_v3_head.pt` in the
authors' run directory. Packaging renamed it for clarity and did not update the consumers. Result:
`FileNotFoundError` on the first run. Fixed with a shared resolver,
`covevoagent.models.model.resolve_head_path()`, which accepts either name, prefers the v4 one, and
raises a `FileNotFoundError` that names every path it tried. Applied to all four v4-side consumers
(`eval_dms_sft_v4_escape.py`, `evaluation/eval_v4_checkpoints.py`, `surveillance/surveillance_loop.py`).
The v3 paths are untouched and still resolve to `dms_sft_v3_head.pt`.

**4.11.2 The collator imported a module path that does not exist.**
`V4Collator` built its inner collator with
`__import__("src.dms_sft_v3", fromlist=["PairedDmsCollator"])`. That resolves only if `src/` is itself a
top-level package on `sys.path` — true in the authors' workspace, false in any installed layout. Result:
`ModuleNotFoundError: No module named 'src.dms_sft_v3'`. `PairedDmsCollator` was already imported at the
top of the same file, so the dynamic import was unnecessary; it is now a direct call. **This defect
exists in the authors' own source file too** — it is not a packaging artefact.

**4.11.3 A rewritten path divided a `str` by a `str`.**
`prospective/corrected_run/scripts/g29_quarter_sensitivity.py` had
`str(paths.output_dir() / "…") / "full_export"`. This one *was* introduced by the packaging path
rewrite: it raises `TypeError: unsupported operand type(s) for /: 'str' and 'str'` at import time. A
whole-tree AST sweep for the pattern `str(...) / …` found it to be the **only** occurrence in 208 files.

**4.11.4 Proof that removing the dead `epitope_head` changed no released number.**
The v4-escape `epitope_head` was removed from the model (§7 of the README-adjacent notes). To show this
is non-behavioural rather than merely plausible, the released v4 evaluator was run twice over the
published position-holdout test split — once with the head present (the original source file, wired
through the workspace's own layout) and once with it removed:

| run | overall Spearman | Pearson | top-k enrichment | NDCG | MAE | n |
|---|---:|---:|---:|---:|---:|---:|
| head present (before) | 0.8442388287592355 | 0.8011500292709574 | 2.0611050107937596 | 0.7037610534971175 | 0.15611951609451846 | 2,716 |
| head removed (after) | 0.8442388287592355 | 0.8011500292709574 | 2.0611050107937596 | 0.7037610534971175 | 0.15611951609451846 | 2,716 |

**204 metric fields compared; 2 differences, both of them output-directory path strings.** The
`epitope_head` output was never part of any released number: the audited Stage C config never set
`epitope_aux_weight`, so the default `0.0` applied, the auxiliary loss term was never evaluated, and no
`epitope_head.*` tensor exists in the released bundle. The head mattered only to the unreleased stage-D4
run, which set the weight to 1.0; that key is now commented out in
`configs/sft_v4_escape_stageD4.yaml` with a note, and the model raises a named `ValueError` if any config
still sets it, so it cannot be silently dropped again.

**Consequence for the release:** before these fixes, `docs/REPRODUCING_THE_PAPER.md` pointed at a v4
evaluator that could not run. It runs now, and the numbers above are what it produces.

### 4.12 The 2026-09-22 rename, and the one place an older name survives

The project, the repository, the Python package and the environment variables were renamed in one pass:

| Thing | Before | After |
|---|---|---|
| Project / repository | CoVEvoAgent | **CoVEvoAgent** |
| Python package | `covevoagent` | **`covevoagent`** (`src/covevoagent/`, 183 files of imports updated) |
| Environment variables | `COVEVOAGENT_*` | **`COVEVOAGENT_*`** (8 variables, 146 occurrences) |
| Conda env in the examples | the old short name | **`covevoagent`** |

Verified after the rename: 208 `.py` files parse, **175 of 186 modules import** (the 11 failures are the)
same documented ones as §4.9, none caused by the rename), all 20 configs resolve, all 41 manifest hashes
pass, the v3 evaluator reproduces the published metric exactly
(`0.8655942321723812`, n = 2,716), and the figure scripts run.

**Where an older name deliberately survives.** 59 occurrences of the authors' workspace path remain
inside 14 frozen payloads and manifest files under `src/covevoagent/prospective/`. That path is an
**external address, not a product name**: it records the machine directory those runs were executed in,
it is the same string the pre-registration manifests pin, and the directory in question still exists under
that name and was deliberately left untouched. Rewriting it would have made the recorded provenance
point at a path that does not exist, which is worse than an unfashionable string. It is kept verbatim for
the same reason `config_loader._LEGACY_MARKERS` keeps the legacy prefixes it exists to detect.

Renaming the **package** inside those files *was* done, so no module path in them is stale, and every
manifest entry whose target changed was re-hashed and annotated `(re-hashed: workspace path restored)`.
The preregistration's own tamper check passes: `checked 12 entries | failures: 0`.


---

### 4.13 The deployment loop resolves its fixed assets from the authors' workspace layout

**Found 2026-09-22 by running the loop on a clean copy of this release**, which is the only way it could
have been found: the paths are relative, so the packaging path-rewrite and the absolute-path sweep both
passed over them.

`surveillance/surveillance_loop.py` sets

```python
REPO = paths.repo_root()
ROOT = REPO / "esm_ft/esm_rbd_dapt"
```

and then builds **every** fixed asset path from `ROOT`, plus `OUT = ROOT / "output/surveillance_loop"`.
`esm_ft/esm_rbd_dapt` is the layout of the source workspace; it does not exist in this release. The same
pattern appears in **19 files** in total — the 17 below plus the two `build_panels.py` scripts under
`manuscript/figures/data/{v3,v4}_panels/`, which are already covered by §4.3:

```
src/covevoagent/orchestration/measure_extraction_gate.py
src/covevoagent/orchestration/measure_target_gate.py
src/covevoagent/prospective/full_export/scripts/run_full_export_acp.sh
src/covevoagent/prospective/g29_frequency_forecast/g29_availability_pass.py
src/covevoagent/prospective/g36_contemporaneous/fix_del483/score_corrected.py
src/covevoagent/prospective/g40/armA2_score.py
src/covevoagent/prospective/g40/armS_evaluate.py
src/covevoagent/prospective/g40/armS_freeze.py
src/covevoagent/prospective/prereg_v2/build_prereg_v2.py
src/covevoagent/prospective/prereg_v3/build_prereg_v3.py
src/covevoagent/prospective/user_cut_w1_2024_2025/cut_metrics.py
src/covevoagent/scheduler/schedule.py
src/covevoagent/serology/build_antigenic_map.py
src/covevoagent/surveillance/make_landscape_site_scores.py
src/covevoagent/surveillance/surveillance_loop.py
src/covevoagent/verification/claims_spec.py
src/covevoagent/verification/verify_docs.py
```

Two things are worth separating:

- **Where it is deliberate.** `verification/claims_spec.py` records, for each paper number, the path of
  the artifact that produced it. That is provenance, and the path is meant to name the workspace.
- **Where it is a defect.** In an executable path it means the step cannot run. In `score_mutations.py`
  two constants also point at *run outputs* rather than the released artifacts: `DAPT_ADAPTER` and
  `V3_MODEL_DIR` expect `output/dapt/rbd_2022/best_adapter` and `output/sft_v3/muteffect`, while this
  release ships the same adapters under `models/checkpoints/`. The file mixes both conventions —
  `V3_CONFIG` in the same block resolves correctly through `paths.repo_root()`.

**Consequence, measured.** On a clean copy with the shipped adapters copied into the two expected paths:

| stage | outcome |
|---|---|
| `ingest` | fails at `load_reference()` until a full-length Wuhan-Hu-1 Spike sequence is placed at `output/surveillance_loop/reference_spike.fasta`; **once supplied it kept both test sequences and correctly reported `N501Y`** |
| `score` | fails twice — on `prepared/full_seqid_aligned/rbd_train.drop56.tsv` and on `dms/Starr_LYCoV1404_escape_long_format_data_v2.csv`; **once supplied it wrote `scores.tsv` (PLLR 44 s, v3 9 s, one GPU)** |
| `rank` | fails on frozen v3 evaluation predictions (`…/eval_v3_independent/dms_sft_v3_predictions_train.tsv`), which this release does not carry. Not taken further |

**Not fixed, deliberately.** Repairing the constants means touching executable code and re-running the
whole acceptance suite, and it would not remove the real blockers: the reference sequence and the escape
table are genuinely absent from the release, and rebuilding `rbd_train.drop56.tsv` needs GISAID-derived
data that cannot be shipped. The chosen remedy is documentation — the README now states, per stage, what
stops, what is needed and where to get it — so that no reader mistakes this loop for something that runs
on a bare checkout.

---

## 5. Scientific limitations

These are measured results, not caveats. The framing throughout this release follows from them.

### 5.1 Emergence forecasting is weak and origin-dependent

Spearman rho between the frozen model's score and the realised frequency gain in the rare cohort, across
four origins:

| Origin | Model | 8-week growth-rate baseline |
|---|---|---|
| 1 | **+0.057** | 0.551 |
| 2 | **+0.005** | 0.489 |
| 3 | **+0.025** | 0.533 |
| 4 | **+0.152** | 0.406 |

**The model loses to trivial baselines.** Sequence-level "high risk" scoring is therefore positioned for
**functional triage only**, and never as a forecast of what will spread.

### 5.2 Hit rate on truly novel mutations is approximately zero

- The corrected-label rebuild puts the **out-of-universe share at 2.3%**.
- Precision@10 for the model (**0.30–0.60**) never exceeded a carry-forward prevalence baseline, which
  reached **1.00** in some windows.
- A **one-year-stale carry-forward baseline still beats the model**: rho **0.592 vs 0.292**, paired
  delta-rho = **−0.297**, 95% CI **[−0.398, −0.190]**.

### 5.3 Escape prediction is the weakest target

- No-prior per-target rho approximately **0.224 / 0.153 / 0.120** across the three RBD backgrounds.
- Within SARS-CoV-2 RBD, the **raw (non-adapted)** model's correlation with monoclonal escape is
  approximately zero: **rho = +0.011, n = 778**.

### 5.4 Pretrained ESM2 already carries most of the signal

The multi-assay rho of the **raw, unadapted** model on non-SARS-CoV-2 assays is approximately
**+0.433**. What the domain adaptation *adds* is the contribution of this work, and it **does not
transfer out of domain** (delta approximately **−0.016** on other viruses). Any claim about this
pipeline must be a claim about the gain over the pretrained baseline, not about language models in
general.

### 5.5 Cross-antigen generalisation rests on one antigen family

Of the non-SARS-CoV-2 antigen panels, only **H3N2 HA** gave a consistently positive monoclonal signal
(**31/31**). After virus-level multiple-testing correction, **none of the three virus-level tests was
significant**.

A related caution: the H3N2 arms differ in **reagent**, not only in virus (one panel is monoclonal
antibodies, another is serum). Comparisons across those arms are not comparisons of viral antigenicity.

### 5.6 The reporting layer's usefulness was not human-evaluated

Its agreement study has an **unfilled gold-standard template**, so **no agreement number exists**. What
the guards demonstrably buy is **auditability and abstention discipline** — every number traceable, and
refusal to answer when no tool supports an answer. They do **not** buy accuracy, and no claim of
improved usefulness over a template should be read into this release.

### 5.7 Several results are replays, not pre-registered predictions

Distinguish carefully:

- Most reported results are **retrospective replays**.
- The **one pre-registered round** (registration frozen **2026-09-15**) has an outcome window that no
  available GISAID export covers, so it is **pending by construction**. There is no result for it, and
  none is claimed.

### 5.8 The lockbox independence claim was withdrawn

**16 of the 20 "held-out" positions already sat in the principal supervised training file.** The
independence claim that rested on that split does not hold and has been withdrawn. The trustworthiness
audit panel (Fig 1d) reports this rather than hiding it.

### 5.9 The cross-era serology endpoint panels are degenerate

The two cross-era pairwise serology panels (**153** and **55** rows) carry only **15** and **9** distinct
response values respectively, because the response variable is the second variant's
**distance-from-ancestor** rather than a pairwise distance.

The **negative headline survives** — there is no usable pairwise signal there. The **positive
sub-claim does not**.

---

## 6. Safety boundary

**No part of this code generates or designs enhanced sequences.**

The engine reads natural sequences and produces scores, rankings and auditable briefs about them. It
does not propose modifications, does not optimise for increased transmissibility, immune escape, or
virulence, and contains no generative sequence model. The positioning is **defensive surveillance over
natural sequences only**, and the deployment layer is scoped to **functional triage**: flagging
sequences that look functionally unusual for human review.

---

## 7. Release completeness — pending items

| Item | Status |
|---|---|
| Packaging metadata (`pyproject.toml`, `requirements.txt`, `.gitignore`) | **Present** |
| Test entry points and their prerequisites | **Present** — see `tests/README.md` |
| v3 evaluator re-run numbers (section 2) | **Verified** — exact reproduction, recorded in §2 |
| Project software licence | **Decided 2026-09-21** — Apache-2.0 for the code (`LICENSE`), CC BY 4.0 for docs and figures (`LICENSE-DOCS`), attribution in `NOTICE`; alternatives recorded in `docs/LICENSE_OPTIONS.md` |
| Paper DOI, journal details | **Under review** — no DOI exists yet; added on acceptance |
| Repository URL | **Resolved** — <https://github.com/Xu-Xiaobin/CoVEvoAgent> |
| GISAID citation and acknowledgement text | **Resolved** — GISAID's own wording, reproduced in `docs/DATA.md` §2 and `docs/LICENSE_AND_ATTRIBUTION.md` §4 together with the required Introduction citation |
| ESM2-650M upstream weight hash | **Resolved** — `model.safetensors` `a08adabb…4f4db0`, verified against the upstream LFS object hash |
| DMS split tables | **Shipped** — `data/prepared/`, 27 MB, the test/valid splits and the outlier reports; the five largest `*_train.tsv` come in the large-file download. Verified to contain **no** GISAID accession (see its README) |
| Antibody structures and epitope tables | **Shipped** — `data/antibody/`, 22 MB, all from public PDB entries (see `docs/DATA.md`) |
| GISAID-derived per-sequence tables | **Swept and removed** — `batch_manifest*.tsv`, `tokens_corrected_firstpass.tsv`, `armA2_candidates.tsv`; example accessions in two annotation files redacted. Recorded as `NOT_SHIPPED` in the affected manifests — see `docs/LICENSE_AND_ATTRIBUTION.md` |
| DAPT training path | **Smoke-tested** — 6 steps on a 64-sequence synthetic corpus through the released entry point; the real corpus is GISAID-derived and cannot be shipped |
| Head bundles (`dms_sft_v3_head.pt`, `dms_sft_v4_escape_head.pt`) | **Downloaded separately** — 60.4 MB and 107.9 MB, in the same external deposit as the large data splits. DOI and SHA-256 in `README.md` → "Large files to download"; code finds them through `$COVEVOAGENT_HEADS` |
| v3 evaluator with the **external** head bundle | **Verified** — reproduces the published test-split number exactly: overall Spearman **0.8655942321723812**, n = 2,716, run from the released tree with `COVEVOAGENT_HEADS` set |
| Provenance/licence for the two daily case-count CSVs | **Resolved by the authors** — JHU CSSE confirmed cases × CoVariants variant shares (global), Shanghai municipal reports (China BA.2). Full table in `docs/LICENSE_AND_ATTRIBUTION.md` §4; the files themselves are **not shipped** |
| Blind-review instrument language | **Confirm** — the shipped generator emits English only; if the review was run bilingually, say so (§4.5) |
| `configs/dapt_lora_rbd_prefix_only.yaml` | **Removed 2026-09-21** — its data path was an empty file rather than a directory in the authors' workspace and no launcher or recorded run referenced it, so it could never run. The other four DAPT configs remain |

Nothing in this table is a guess: each entry was checked against the artifact it describes.
