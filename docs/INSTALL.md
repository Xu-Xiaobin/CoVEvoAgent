# Installing CoVEvoAgent

This document covers the environment, the external resources that are **not** redistributed with this
repository, the environment variables that control where everything lives, and how to check that the
installation is sound.

---

## 1. What you need

### Python

**Python 3.10.** The authors' reference environment is a conda environment named `esm_rbd_dapt`.

### Package versions

The exact clean-room set is in [`../constraints.txt`](../constraints.txt) (torch 2.6.0,
transformers 5.9.0, peft 0.19.1, plus the scientific stack). Install with:

```bash
conda create -n covevoagent python=3.10 -y
conda activate covevoagent
pip install -c constraints.txt \
  torch transformers peft numpy pandas scipy scikit-learn biopython datasets \
  accelerate fair-esm pyyaml tqdm safetensors matplotlib pyarrow tensorboard pytest
```

Optional extras (`deepspeed`, `umap-learn`, `openpyxl`, `requests`) are not part of the
minimal verified set; install them separately if you use those legs.

> **Packaging metadata.** `pyproject.toml` and `requirements.txt` are included in this repository; the
> command above pins the exact verified versions. Put `src/` on `PYTHONPATH` as shown in section 4.

### A note on the transformers major version — read this

The released code was run with **transformers 5.x** (the shipped `config.json` files record
`transformers_version: 5.9.0`). If you install transformers 4.x, `AutoModelForMaskedLM` loading of
ESM **should** still work, but this combination was **not tested by us**. If you hit a loading problem,
the first thing to change is the transformers version.

### Hardware

| Workload | What was used |
|---|---|
| DAPT and SFT training | **1–4 x H100 80 GB** with DeepSpeed ZeRO-2 |
| Inference and scoring | A single GPU |
| Split building and most analysis | CPU only |

You do not need a GPU to build splits, resolve configs, or run the scheduler.

### External command-line tools that are **not** bundled

These are only needed for the optional phylogeny legs:

| Tool | Used for | Notes |
|---|---|---|
| IQ-TREE 2 | Maximum-likelihood phylogenies (step 8) | optional |
| TreeTime | Time-scaled trees | optional |
| Nextclade 3.23.0 | Lineage assignment / clade annotation | optional |
| MMseqs2 | Sequence clustering | optional |

**R and Racmacs are not required.** The antigenic cartography code in `src/covevoagent/serology/` is a
Python re-implementation of the Racmacs-style optimisation.

---

## 2. Resources you must obtain yourself

Nothing below is redistributed with this repository. Every link points at the genuine upstream source.

### ESM2-650M base weights (required)

The released checkpoints are LoRA adapters plus head bundles; they do **not** contain the backbone.
Download the backbone once:

```bash
huggingface-cli download facebook/esm2_t33_650M_UR50D \
  --local-dir "$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D"
```

- Upstream model id: **`facebook/esm2_t33_650M_UR50D`**
- Upstream licence: **MIT**
- Size: approximately **2.6 GB**
- The authors did **not** redistribute these weights.

The public download-and-checksum path for the base weights was **NOT VERIFIED** end-to-end by us.

> **Do not fetch `tokenizer.json` by hand.** The upstream ESM2 repository does not ship that
> file. A per-file `curl` loop can leave a 15-byte `Entry not found` file that makes
> `AutoTokenizer` fail with `JSONDecodeError`; use `huggingface-cli download` as above, or remove
> any such file and let the tokenizer load from `vocab.txt` + `tokenizer_config.json`.

### Head bundles

**Two head bundles are not in the repository** (`covevo_head.pt` 63.3 MB and
`covevo_escape_head.pt` 107.9 MB — the larger one exceeds GitHub's per-file limit). Download them
via the links in the "Data and models" section of [`../README.md`](../README.md), put both in one
directory, verify them against `CHECKSUMS.heads.sha256` from the record, and export:

```bash
export COVEVOAGENT_HEADS=/path/to/that/directory
```

`resolve_head_path()` finds them automatically; if it cannot, it says so and names
`COVEVOAGENT_HEADS` in the error.

### Sequence data (required for training and for the prospective replays)

GISAID's Database Access Agreement does **not** permit redistribution of the sequences or of
sequence-derived tables. You must obtain your own GISAID EpiCoV export.

**The exact export the paper used:** EpiCoV **Nucleotide Sequences (FASTA)**, filter
"Complete" + "Collection date complete", at most 10,000 records per download, snapshot
**2026-09-13/14**, window **2024-09-01 to 2026-09-01** — two archives, 45 date chunks,
**416,178 records** in total.

**The DAPT training corpus:** GISAID Spike protein export **`spikeprot0723`** (2019-12 to 2025-07).

### Third-party DMS and serology data (required for SFT and for the serology analyses)

| Dataset | Upstream source |
|---|---|
| Starr et al. SARS-CoV-2 RBD DMS (ACE2 binding, RBD expression, LY-CoV1404 escape) | Bloom lab on GitHub, organisation `jbloomlab` |
| Wilks et al. 2023, *Science* **382**:eadj0070 — antigenic cartography ID50 titres | DOI [10.1126/science.adj0070](https://doi.org/10.1126/science.adj0070) |
| Wang et al. 2024 — antigenic cartography with hamster sera | bioRxiv [10.1101/2024.04.05.588359](https://doi.org/10.1101/2024.04.05.588359); published in *J Virol*, [10.1128/jvi.00948-24](https://doi.org/10.1128/jvi.00948-24) |
| ProteinGym (Notin et al. 2024) substitution assays | [proteingym.org](https://proteingym.org) |
| PDB structures | [7MMO](https://www.rcsb.org/structure/7MMO) (bebtelovimab / LY-CoV1404 Fab + Spike S1) and [7MM0](https://www.rcsb.org/structure/7MM0) (B1-182.1 complex) |
| Non-SARS-CoV-2 DMS panels | H3N2 HA (HK19 / Perth09), H5N1 HA, RSV F, rabies G, Lassa GPC, and a sarbecovirus homolog survey — from their original publications and repositories |

> **Attribution correction.** This dataset is sometimes mis-cited as "Grewar 2024". **That attribution
> is wrong** — there is no author named Grewar. The correct citation
> is **Wang et al. 2024** (bioRxiv 10.1101/2024.04.05.588359; *J Virol* 10.1128/jvi.00948-24).

### The DMS split tables the configs point at

The five largest `*_train.tsv` tables are in the Zenodo deposit; the **valid/test tables are shipped**
under `data/prepared/` (27 MB, 11 tables, no GISAID content). See
[`data/prepared/README.md`](../data/prepared/README.md) for provenance and hashes, and
[`DATA.md`](DATA.md) §5 for the layout and required columns.

```bash
python -m covevoagent.training.prepare_dms_v2_splits
python -m covevoagent.training.prepare_dms_v3_features
python -m covevoagent.training.prepare_dms_v3_features_foldwise
python -m covevoagent.training.split_dms_dataset
```

---

## 3. Environment variables

Nothing in this package hard-codes a machine-specific location. `src/covevoagent/paths.py` resolves six
variables, each falling back to a sensible default derived from the repository root.

| Variable | Default | What lives there |
|---|---|---|
| `COVEVOAGENT_ROOT` | repository root | everything below, unless overridden |
| `COVEVOAGENT_DATA` | `<root>/data` | datasets you prepared or downloaded |
| `COVEVOAGENT_MODELS` | `<root>/models` | ESM2 base weights and trained adapters |
| `COVEVOAGENT_OUTPUT` | `<root>/output` | run outputs (logs, JSON, checkpoints) |
| `COVEVOAGENT_CACHE` | `<root>/.cache` | large intermediates you can delete freely |
| `COVEVOAGENT_ESM2` | `<COVEVOAGENT_MODELS>/esm2_t33_650M_UR50D` | the ESM2-650M backbone |

A typical layout on a machine with a scratch volume:

```bash
export COVEVOAGENT_ROOT=/scratch/covevoagent
export COVEVOAGENT_MODELS=/scratch/hf
export COVEVOAGENT_DATA=/scratch/covevoagent/data
export COVEVOAGENT_ESM2=/scratch/hf/esm2_t33_650M_UR50D
```

Inputs default to read-only. Outputs are never written back into the repository source tree, and are
never written into `COVEVOAGENT_DATA` unless you explicitly configure that.

---

## 4. Make the package importable

The release is a plain source tree; it does not need to be built.

```bash
export PYTHONPATH=/path/to/CoVEvoAgent_public/src:$PYTHONPATH
```

Some entry points also run correctly as scripts directly (`python src/covevoagent/.../script.py`), but
using `python -m covevoagent.<subpackage>.<module>` with `src/` on `PYTHONPATH` is the supported form,
because the released modules import each other as `covevoagent.*`.

---

## 5. Path placeholders in configs

YAML configs use `${VAR}` placeholders instead of absolute paths. They are expanded at load time by
`covevoagent.config_loader.load_config()`.

| Placeholder | Expands to |
|---|---|
| `${ROOT}` | `paths.repo_root()` |
| `${DATA}` | `paths.data_dir()` |
| `${MODELS}` | `paths.models_dir()` |
| `${OUT}` | `paths.output_dir()` |
| `${CACHE}` | `paths.cache_dir()` |
| `${ESM2}` | `paths.esm2_base_dir()` |

Expansion is recursive and `~` is expanded too. Because the placeholder layer only rewrites *paths*,
the scientific content of a config — hyper-parameters, feature lists, split columns, thresholds — is
untouched: changing a placeholder changes where a file is read from, never what is computed.

A released example: `src/covevoagent/training/configs/dapt_lora_rbd.yaml`.

Configs produced before this release carried absolute paths from the authors' cluster.
`find_legacy_paths(cfg)` reports any such string so you can fix it, and `rewrite_legacy_paths(cfg)`
performs a best-effort re-rooting so that an old file still loads. The **20** released configs contain
**zero** legacy absolute paths — verified.

---

## 6. Check your installation

```bash
python -c "from covevoagent import paths; print(paths.describe_environment())"
ls "$COVEVOAGENT_ESM2/model.safetensors"

python - <<'PY'
import glob
from covevoagent.config_loader import load_config, find_legacy_paths
files = sorted(glob.glob("src/covevoagent/training/configs/*.yaml"))
bad = [f for f in files if find_legacy_paths(load_config(f))]
print("configs:", len(files), "legacy:", len(bad))
PY
```

Expected on a clean checkout: `configs: 20 legacy: 0`.

The reporting layer's offline self-tests do not run as shipped (legacy `agentkit` imports and two
author paths in self-test scripts); the rest of the package is unaffected.

## 7. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `ModuleNotFoundError: No module named 'covevoagent'` | `src/` is not on `PYTHONPATH` (section 4) |
| `ModuleNotFoundError: No module named 'agentkit'` | Known reporting-layer defect: the modules import the legacy name `agentkit`; rename those imports to `covevoagent.reporting` (see `USAGE.md` §6) |
| `Unknown placeholder ${...}` | A config references a placeholder name that is not one of the six in section 5 |
| ESM fails to load, or head shapes mismatch | transformers major version (section 1) |
| `KeyError` on an assay or target name | The head bundles ship fixed vocabularies of 3 assays and 3 targets — see [`MODELS.md`](MODELS.md) |
| CUDA OOM during training | Training was run on 1–4 x H100 80 GB with DeepSpeed ZeRO-2; configs for ZeRO-2/ZeRO-3 ship in `src/covevoagent/training/configs/deepspeed_zero2.json` and `deepspeed_zero3.json` |
| conda create fails with HTTP 403 on the PyTorch channel | The host's configured channel is unavailable; retry with `--override-channels -c defaults` (or your working mirror) |
| pip fails with `SSL: UNEXPECTED_EOF_WHILE_READING` on an extra index | The pip config carries an unreachable extra index (for example an NVIDIA mirror); run with `PIP_CONFIG_FILE=/dev/null` and one working `--index-url`, or remove the extra index from the pip config |
| `TensorBoardCallback requires tensorboard` | Install `tensorboard` (now included in `requirements.txt` / the README command); all released configs set `report_to: tensorboard` |
