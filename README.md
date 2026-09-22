# CoVEvoAgent

**A sequence-only engine for SARS-CoV-2 Spike antigenic evolution.**

CoVEvoAgent predicts the functional effect of SARS-CoV-2 Spike mutations from protein sequence alone —
no structures, no laboratory measurements at inference time. It is built for **functional triage**:
flagging which circulating variants look functionally unusual, so that limited experimental capacity goes
to the right places.

- Model: ESM2-650M + LoRA domain adaptation (DAPT) + supervised fine-tuning on deep mutational scanning
  labels (DMS SFT, variants v2 / v3 / v4-escape).
- Task: per-mutation effect scores, immune-escape scores against a named antibody, and a composite risk
  ranking for a sequence batch.
- Position: triage only. The model does **not** forecast emergence.

> **Safety.** Nothing here generates, designs, or recommends enhanced sequences. The code reads natural
> sequences; it does not write them.

## What is in this repository

| Component | In the repository? |
|---|---|
| Training / evaluation / analysis code | Yes |
| DAPT LoRA adapter (`dapt_rbd_2022`) | **No** — 11.7 MB, in the large-file download |
| Formal v3 model, checkpoint-800 | Adapter **no** (24.4 MB), head bundle **no** (60.4 MB) — both in the download |
| v4-escape Stage C model | Adapter **no** (23.3 MB), head bundle **no** (107.9 MB) — both in the download |
| Figure code + frozen per-panel CSVs | Yes |
| ESM2-650M base weights (2.6 GB) | **No** — download from Hugging Face |
| GISAID sequences and sequence-derived tables | **No** — GISAID terms forbid redistribution |
| Third-party DMS and serology datasets | **No** — obtain from the original sources |
| DMS train/valid/test splits the configs read | **Partly** — the five largest `*_train.tsv` are in the download; the smaller valid/test splits and the outlier reports ship here (all of `data/prepared/` is GISAID-free) |
| Antibody structures and derived epitope/Fv tables | **Yes** — `data/antibody/`, 22 MB, public PDB entries |

## Requirements

| | |
|---|---|
| Python | 3.10 |
| GPU | One CUDA GPU for training and scoring; the figure scripts need none |
| Verified package set | `torch==2.6.0`, `transformers==5.9.0`, `peft==0.19.1` + numpy, pandas, scipy, scikit-learn, biopython, datasets, accelerate, fair-esm, pyyaml, tqdm, safetensors, matplotlib, pyarrow |
| Environment variables | `COVEVOAGENT_ROOT`, `_DATA`, `_MODELS`, `_OUTPUT`, `_CACHE`, `_ESM2`, `_HEADS`, `_ENV` |
| LLM API key | Needed **only** by the reporting layer; the offline mock needs none |

The released code was run with **transformers 5.x**. Transformers 4.x will probably load the ESM backbone
through `AutoModelForMaskedLM`, but that combination was **not tested by us**, and the released
`config.json` files record `transformers_version: 5.9.0`.

## Installation

```bash
git clone https://github.com/Xu-Xiaobin/CoVEvoAgent.git
cd CoVEvoAgent

conda create -n covevoagent python=3.10 -y && conda activate covevoagent
pip install torch==2.6.0 transformers==5.9.0 peft==0.19.1 numpy pandas scipy scikit-learn \
  biopython datasets accelerate fair-esm pyyaml tqdm safetensors matplotlib pyarrow

export PYTHONPATH=$PWD/src
export COVEVOAGENT_DATA=$PWD/data COVEVOAGENT_MODELS=$PWD/models

python -c "from covevoagent import paths; print(paths.describe_environment())"
```

Then fetch the ESM2 backbone and the large files this repository does not carry:

```bash
# 1. base weights (2.6 GB, not redistributed here)
huggingface-cli download facebook/esm2_t33_650M_UR50D \
  --local-dir "$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D"

# 2. the adapters, head bundles and large data splits — see the next section
```

`src/covevoagent/paths.py` resolves every location from the environment; nothing machine-specific is
hard-coded, and YAML configs use `${ROOT} ${DATA} ${MODELS} ${OUT} ${CACHE} ${ESM2}` placeholders expanded
at load time. To keep data and outputs on a different volume, set `COVEVOAGENT_ROOT` before the others.

Exact verified package set and troubleshooting: [`docs/INSTALL.md`](docs/INSTALL.md).

## Large files to download

Ten files — the model weights and the five largest data splits — are **not in this repository**. They are
deposited as one **Zenodo** record, together with three reference files that describe them, and must be
downloaded once and placed as the table below says. Everything else (code, configs, the smaller splits,
the frozen figure data) is already here.

**Zenodo DOI: [10.5281/zenodo.22893830](https://doi.org/10.5281/zenodo.22893830)** —
record: <https://zenodo.org/records/22893830>

### What is in the deposit

The deposit keeps the repository layout, so **placing the files is one command** — no renaming, nothing to
sort out by hand.

| File in the deposit | Size | SHA-256 (first 16) | Where it goes |
|---|---:|---|---|
| `files/data/prepared/dms_v3/dms_v3_train.tsv` | 32.35 MB | `3e24b148fe99b490` | clone root |
| `files/data/prepared/dms_v2/position_holdout_noextreme/dms_v2_position_noextreme_train.tsv` | 29.86 MB | `cefb32fd066eee84` | clone root |
| `files/data/prepared/tier2_panel/tier2_train.tsv` | 22.53 MB | `323732251c3361b8` | clone root |
| `files/data/prepared/le2021_06/dms_v3_le2021_06_train.dapt_final.tsv` | 8.21 MB | `62e1f808dee67d6c` | clone root |
| `files/data/prepared/multi_antibody/multi_ab_train.tsv` | 6.77 MB | `29aea97eed0c8930` | clone root |
| `files/models/checkpoints/sft_v4_escape_stageC/adapter/adapter_model.safetensors` | 23.33 MB | `ad0a7746317126d0` | clone root |
| `files/models/checkpoints/sft_v3_muteffect_c800/adapter/adapter_model.safetensors` | 23.33 MB | `db3da822e27431aa` | clone root |
| `files/models/checkpoints/dapt_rbd_2022/adapter_model.safetensors` | 11.69 MB | `4f9f67e6c3211efc` | clone root |
| `dms_sft_v3_head.pt` | 60.4 MB | `a3283d45e22e0190` | your `COVEVOAGENT_HEADS` directory |
| `dms_sft_v4_escape_head.pt` | 107.9 MB | `f0e9b7269d68f148` | your `COVEVOAGENT_HEADS` directory |
| `MANIFEST.tsv` | — | — | reference only — every file with its bytes, SHA-256 and destination |
| `CHECKSUMS.sha256` | — | — | the eight clone-root files, relative paths |
| `CHECKSUMS.heads.sha256` | — | — | the two head bundles, relative paths |

Every path under `files/` is the path it must occupy inside your clone.

### Download and place the files

```bash
cd /path/to/your/CoVEvoAgent            # the cloned repository
DL=/path/to/zenodo_download             # where you saved the deposit

# 1. the eight clone-root files: one command, because the deposit keeps the layout
cp -r "$DL/files/." .

# 2. the two head bundles go in one directory of your choice
mkdir -p ~/covevoagent_heads
cp "$DL"/dms_sft_v*_head.pt ~/covevoagent_heads/
export COVEVOAGENT_HEADS=~/covevoagent_heads

# 3. verify the eight (from the clone, where they now are)
cp "$DL/CHECKSUMS.sha256" . && sha256sum -c CHECKSUMS.sha256

# 4. verify the two heads (from the heads directory, where they now are)
cd ~/covevoagent_heads
cp "$DL/CHECKSUMS.heads.sha256" . && sha256sum -c CHECKSUMS.heads.sha256
```

The two checksum files use plain relative filenames, so each one is meant to be run **in the directory
that holds the files it describes** — step 3 in the clone, step 4 in `~/covevoagent_heads`. All ten lines
must report `OK`. If you put the heads somewhere else, run step 4 there instead; nothing else changes.

Then confirm the install before doing anything else:

```bash
python -c "from covevoagent import paths; print(paths.data_dir(), paths.models_dir())"
python -m covevoagent.training.eval_dms_sft_v3 --help    # usage, not an error
```

### If the head bundles are missing

`resolve_head_path()` looks **first** next to the adapter in `models/checkpoints/<model>/` and **then** in
`$COVEVOAGENT_HEADS`. If neither holds the file it raises a `FileNotFoundError` naming every path it tried,
so a half-installed checkout fails loudly instead of silently scoring from an untrained head.

**The two heads are not interchangeable**: the v3 head takes a 10,302-wide fused feature vector and the
v4 head takes 14,142, so each entry point requests the one it needs by name rather than searching.

### Why these ten files and not others

Everything above 5 MB that the **code reads at run time** is in the deposit. Frozen artefacts that only
document past runs stay in the repository (the pre-registration payloads, `risk_rank.json`,
`g36_universe.json`, the figure panel inputs), because they are small, they are what the paper's numbers
are traced to, and removing them would make the released figures unreproducible for no size benefit.

### If you need to know which v3 adapter you have

The v3 training run kept several adapters. **`best_adapter/` in that run directory is checkpoint-300, not
the released checkpoint-800**, and the two differ. The deposit carries the checkpoint-800 version
(`db3da822…`); check the hash rather than trusting a directory name.

## Quickstart

**1. Check the install.** Path resolution is environment-driven, and configs are checked for leftover
absolute paths:

```python
from covevoagent import paths
from covevoagent.config_loader import load_config, find_legacy_paths

print(paths.describe_environment())
cfg = load_config("src/covevoagent/training/configs/sft_v3_noprior.yaml")
print(find_legacy_paths(cfg))   # expected: []
```

**2. Score a batch of mutations.** The deployment loop is a four-verb CLI — `ingest`, `score`,
`rank`, `calibrate` — that ends in a machine-readable `risk_rank.json`.

> **Before you start: this loop needs assets that are in neither this repository nor the deposit.**
> Read [Deployment loop: what it needs](#deployment-loop-what-it-needs) below. The commands are correct;
> they will not run on a bare checkout.

```bash
# `ingest` writes batch_manifest.tsv and qc_report.json
python -m covevoagent.surveillance.surveillance_loop ingest \
  --fasta batch.fasta --metadata metadata.tsv --outdir output/batch_demo

# `score` writes scores.tsv (GPU; resumable)
python -m covevoagent.surveillance.surveillance_loop score \
  --manifest output/batch_demo/batch_manifest.tsv --outdir output/batch_demo

# `rank` writes risk_rank.json and surveillance_report.md
python -m covevoagent.surveillance.surveillance_loop rank \
  --scores output/batch_demo/scores.tsv \
  --manifest output/batch_demo/batch_manifest.tsv --outdir output/batch_demo
```

`rank` truncates the weekly-frequency series at the batch's own last collection date, so
`g11_latest_freq` can never be a value that was not yet observable; mutations with no
observation by that date are reported as `covered: false`, never as zero. Pass
`--escape-channel v3` (default) or `--escape-channel v4:<target>` to declare which escape
head is in play — mixing them in one scores file is refused. `ingest` and `score` accept
`--limit N` for a quick trial run.

**3. Regenerate the figures.** The figure scripts read frozen per-panel CSVs and need no GPU:

```bash
cd manuscript/figures && python make_fig1.py    # then make_fig2.py ... make_figS11.py
```

The reporting layer additionally needs an LLM API key, and it is the **only** part of the project
that does. Copy the template and fill it in:

```bash
cp src/covevoagent/reporting/.env.example src/covevoagent/reporting/.env   # then edit it
export COVEVOAGENT_ENV=~/.config/covevoagent/.env    # or keep it outside the source tree
```

The offline mock needs no key at all. See [`docs/USAGE.md`](docs/USAGE.md).

## Deployment loop: what it needs

`ingest → score → rank` is the deployment path, and it is the one part of this release that cannot run
on a fresh checkout. That is stated rather than hidden: the loop has not been executed end to end in
this environment (see [Testing status](#testing-status)), and the fixed assets it reads live in the
authors' workspace layout, not here.

**Measured 2026-09-22** by running the three commands on a clean copy and supplying the missing pieces
one at a time. These are the blockages, in the order they appear:

| Step | What it stops on | What it needs | Where to get it |
|---|---|---|---|
| `ingest` | `FileNotFoundError: no reference source: cache missing and GISAID FASTA absent` | A **full-length Wuhan-Hu-1 Spike protein sequence** (≥541 aa; the 1,273 aa reference is what the paper used). It is read from `output/surveillance_loop/reference_spike.fasta` relative to the code's own root, or from `spikeprot0723.fasta` | Public: the reference protein `YP_009724390.1`. Or your own GISAID export, in which case the cache is written automatically |
| `score` | `FileNotFoundError: …/prepared/full_seqid_aligned/rbd_train.drop56.tsv` | That table (363 MB), read to obtain the reference RBD for mutation numbering | Not redistributed — rebuild it with the pipeline in [`docs/DATA.md`](docs/DATA.md) §3 |
| `score` | `FileNotFoundError: …/dms/Starr_LYCoV1404_escape_long_format_data_v2.csv` | The LY-CoV1404 escape DMS table (7.2 MB), used for per-site escape priors | Public — Starr et al., the LY-CoV1404 escape dataset |
| `score` | nothing — it completes | The three adapters, but from `output/dapt/rbd_2022/best_adapter` and `output/sft_v3/muteffect`, **not** from `models/checkpoints/` | Copy or link the released adapters from `models/checkpoints/` into those two paths |
| `rank` | `FileNotFoundError: …/eval_v3_independent/dms_sft_v3_predictions_train.tsv` | Frozen v3 evaluation predictions for the train/valid/test splits, plus the weekly-frequency series | Regenerate by running the v3 evaluator over the shipped splits; the route is in [`docs/REPRODUCING_THE_PAPER.md`](docs/REPRODUCING_THE_PAPER.md) §5 |

Once those are in place the loop behaves as documented — verified on a copy: `ingest` kept both test
sequences and identified `N501Y`; `score` produced `scores.tsv` (PLLR 44 s + v3 9 s on one GPU);
the `rank` block above is the last recorded stoppage. Paths are resolved from the environment, so the
data tree can live anywhere; only the loop's own fixed paths are still relative to the package.

The **reporting layer** ([`docs/USAGE.md`](docs/USAGE.md) §6) needs only a scored batch as input, so it
can be exercised against any `risk_rank.json` you produce, including one from a partial run.

## Repository layout

```
CoVEvoAgent/
├── README.md                     this file
├── CITATION.cff                  citation metadata (DOI, licence, version)
├── LICENSE  LICENSE-DOCS  NOTICE Apache-2.0 / CC BY 4.0 / attribution notices
├── pyproject.toml  requirements.txt
│
├── src/covevoagent/
│   ├── paths.py                  environment-based path resolution
│   ├── config_loader.py          ${VAR} expansion for YAML configs + legacy-path detection
│   ├── models/                   dms_sft.py, dms_sft_v3.py, dms_sft_v4.py, model.py,
│   │                             metrics.py, dms_scoring.py, data.py, train_utils.py
│   ├── training/                 DAPT and SFT training, evaluators, data prep
│   │   └── configs/              20 released YAML configs
│   ├── evaluation/               independent evaluators, split-conformal calibration,
│   │                             lockbox prep, leakage and ablation checks
│   ├── data_prep/                GISAID cleaning pipeline
│   │   ├── steps/                the eight-step pipeline, 01..08
│   │   ├── gisaid_qc/            independent export QC
│   │   └── phylogeny_protein/  phylogeny_nucleotide/   optional phylogeny legs
│   ├── surveillance/             deployment loop: ingest / score / rank / calibrate / replay
│   ├── prospective/              pre-registered replays, corrected-label rebuild, frozen exports
│   │   └── prereg_v2/  prereg_v3/  g28…g40/  user_cut_w1_2024_2025/
│   ├── benchmark/                three-stage ladder, ProteinGym, cross-antigen panels
│   ├── serology/                 antigenic cartography (no R/Racmacs needed)
│   ├── reporting/                auditable reporting agent, its tools, its evaluation harness
│   ├── scheduler/                cron-style tick/status/serve + alarm calibration
│   ├── orchestration/            decision ledger, batch planning, declared-policy probes
│   └── verification/             claim-level documentation checks
│
├── models/checkpoints/           released LoRA adapters and tokenizers
│   ├── dapt_rbd_2022/            DAPT adapter            (weights: large-file download)
│   ├── sft_v3_muteffect_c800/    formal v3 model, checkpoint-800   (weights: download)
│   └── sft_v4_escape_stageC/     v4-escape Stage C                (weights: download)
│
├── data/
│   ├── prepared/                 DMS train/valid/test splits, GISAID-free
│   │   ├── dms_v3/  dms_v2/  le2021_06/  multi_antibody/  tier2_panel/
│   │   └── README.md             what each split is and where it comes from
│   └── antibody/                 PDB structures, Fv sequences, epitope distances
│
├── manuscript/figures/
│   ├── make_fig1.py … make_fig5.py, make_figS11.py
│   ├── figstyle.py               shared style, fonts in fonts/
│   └── data/                     frozen per-panel CSVs the figure scripts read
│
├── tests/README.md               what can be tested here, and what needs inputs you supply
├── docs/                         INSTALL, USAGE, DATA, MODELS, REPRODUCING_THE_PAPER,
│                                 TESTS_AND_LIMITATIONS, LICENSE_AND_ATTRIBUTION, LICENSE_OPTIONS
└── output/                       run outputs; git-ignored, created by the code on first run
```

## Reproducing the paper

Every figure, table, and supplementary item in the manuscript is traced to a concrete entry point and
its required inputs in [`docs/REPRODUCING_THE_PAPER.md`](docs/REPRODUCING_THE_PAPER.md). That file also
states, per item, whether the resource it needs is shipped here or must be obtained first.

## Testing status

Verified in this release environment (no GPU training was re-run):

- **175 of 186** modules under `src/covevoagent/` import cleanly. The 11 that do not were measured, each in a fresh interpreter, and every one has a specific non-scientific cause — a module designed to be executed rather than imported, an artifact this release does not ship, or a missing optional dependency. The list is in [`docs/TESTS_AND_LIMITATIONS.md`](docs/TESTS_AND_LIMITATIONS.md) §4.9.
- All **20** released YAML configs resolve, with **zero** remaining legacy absolute paths.
- The compact v3 artifact (adapter plus the head bundle extracted from checkpoint-800) reloads into
  `MutationEffectEncoder` with **0 missing and 0 unexpected keys**.

**Not** executed here: DAPT training, SFT training, the deployment loop end-to-end on a real GISAID
batch, the reporting agent against a live LLM, and the phylogeny steps. The public download-and-checksum
path for the base weights was **not** exercised end-to-end.

**What *was* run of the deployment loop (2026-09-22).** `ingest` and `score` were executed on a clean
copy with the external assets supplied, on two synthetic full-length Spike sequences: `ingest` kept both
and reported the intended substitution, and `score` wrote `scores.tsv` (PLLR 44 s, v3 9 s, one GPU). The
run then stopped in `rank` on a frozen evaluation table. The individual steps are exercised; the loop as
a whole has still never completed here. Every stoppage is itemised in
[Deployment loop: what it needs](#deployment-loop-what-it-needs).

Two functional defects in the reporting layer — plus known portability problems in some analysis
scripts — are documented in [`docs/TESTS_AND_LIMITATIONS.md`](docs/TESTS_AND_LIMITATIONS.md).

## Data and models you must obtain yourself

GISAID's Database Access Agreement does not permit redistribution of sequences or sequence-derived
tables, and we did not redistribute the ESM2 base weights or any third-party DMS/serology dataset.
[`docs/DATA.md`](docs/DATA.md) gives the exact upstream sources, the exact GISAID export filter used,
and the scripts that rebuild the split tables from those sources. [`docs/MODELS.md`](docs/MODELS.md)
describes the released checkpoints, including one known inconsistency in the v4-escape head bundle that
we document rather than paper over. The two head bundles themselves are downloaded separately — see
[Large files to download](#large-files-to-download) above.

## Licence and citation

**Source code: Apache License 2.0** ([`LICENSE`](LICENSE)). **Documentation and figure assets:
CC BY 4.0** ([`LICENSE-DOCS`](LICENSE-DOCS)). Attribution notices, including the GISAID acknowledgement
and the third-party credits, are in [`NOTICE`](NOTICE) and
[`docs/LICENSE_AND_ATTRIBUTION.md`](docs/LICENSE_AND_ATTRIBUTION.md); the reasoning behind the licence
choice, and the alternatives that were rejected, are in
[`docs/LICENSE_OPTIONS.md`](docs/LICENSE_OPTIONS.md).

These licences cover the authors' own work only. ESM2-650M is **not** distributed here and remains MIT
upstream; GISAID data is **not** distributed here and remains governed by the Database Access
Agreement, independently of the licences above. The DMS splits in `data/prepared/` are derived from
public Starr / Bloom-lab releases and are redistributed with citation; the files in `data/antibody/`
are public PDB entries.

GISAID's Citation and Acknowledgement Guide requires three separate actions at submission — a citation
in the **Introduction** (Khare et al. 2021,
[10.46234/ccdcw2021.255](https://doi.org/10.46234/ccdcw2021.255)), the standard acknowledgement as the
**first sentence of Acknowledgements**, and a sequence-set identifier in Materials & Methods. The exact
wording of the first two is in [`docs/DATA.md`](docs/DATA.md) §2 and
[`docs/LICENSE_AND_ATTRIBUTION.md`](docs/LICENSE_AND_ATTRIBUTION.md) §4.

If you use this software, please cite the paper:

- **Paper: under review** — no DOI yet, and none is invented here. It carries the author list; this
  repository deliberately does not record author names.

Repository URL: <https://github.com/Xu-Xiaobin/CoVEvoAgent>
