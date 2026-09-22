# Installing CoVEvoAgent

This document covers the environment, the external resources that are **not** redistributed with this
repository, the environment variables that control where everything lives, and how to check that the
installation is sound.

---

## 1. What you need

### Python

**Python 3.10.** The authors' reference environment is a conda environment named `esm_rbd_dapt`.

### Package versions verified on the authors' machine

These are the exact versions present in the environment in which the released results were produced.
They are a verified working set, not a set of hard lower bounds.

| Package | Version | Package | Version |
|---|---|---|---|
| torch | 2.6.0+cu124 | matplotlib | 3.10.9 |
| transformers | 5.9.0 | pyarrow | 24.0.0 |
| peft | 0.19.1 | PyYAML | 6.0.3 |
| numpy | 2.2.6 | tqdm | 4.67.3 |
| pandas | 2.3.3 | safetensors | 0.7.0 |
| scipy | 1.15.3 | umap-learn | 0.5.12 |
| scikit-learn | 1.7.2 | openpyxl | 3.1.5 |
| biopython | 1.87 | requests | 2.34.2 |
| datasets | 4.8.5 | fair-esm | 2.0.0 |
| accelerate | 1.13.0 | deepspeed | 0.19.0 |

Install them with:

```bash
conda create -n covevoagent python=3.10 -y
conda activate covevoagent
pip install \
  torch==2.6.0 transformers==5.9.0 peft==0.19.1 \
  numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 scikit-learn==1.7.2 \
  biopython==1.87 datasets==4.8.5 accelerate==1.13.0 deepspeed==0.19.0 \
  fair-esm==2.0.0 matplotlib==3.10.9 pyarrow==24.0.0 PyYAML==6.0.3 \
  tqdm==4.67.3 safetensors==0.7.0 umap-learn==0.5.12 openpyxl==3.1.5 requests==2.34.2
```

> **Packaging metadata.** A `pyproject.toml` / `requirements.txt` for this release is **PENDING
> UPLOAD**. Until it lands, install with the explicit command above and put `src/` on `PYTHONPATH` as
> shown in section 4.

### A note on the transformers major version — read this

The released code was run with **transformers 5.x** (the shipped `config.json` files record
`transformers_version: 5.9.0`). If you install transformers 4.x, `AutoModelForMaskedLM` loading of
ESM **should** still work, but this combination was **not tested by us**. If you hit a loading problem,
the first thing to change is the transformers version.

The pre-release requirement file carried loose lower bounds, repeated here for reference only:

```
torch>=2.2  transformers>=4.41.0  accelerate>=0.30.0  datasets>=2.19.0  peft>=0.11.0
pyyaml>=6.0  numpy>=1.24  scipy>=1.10  pandas>=2.0  tensorboard>=2.14  tqdm>=4.66
# optional: deepspeed, wandb
```

These bounds are **NOT VERIFIED** against the released code; the pinned table above is the verified set.

### Hardware

| Workload | What was used |
|---|---|
| DAPT and SFT training | **1–4 x H100 80 GB** with DeepSpeed ZeRO-2 |
| Inference and scoring | A single GPU |
| Figure regeneration, split building, most analysis | CPU only |

You do not need a GPU to regenerate the manuscript figures, resolve configs, or run the scheduler.

### External command-line tools that are **not** bundled

These are only needed for the optional phylogeny legs and for exporting figures to vector formats:

| Tool | Used for | Notes |
|---|---|---|
| IQ-TREE 2 | Maximum-likelihood phylogenies (step 8) | optional |
| TreeTime | Time-scaled trees | optional |
| Nextclade 3.23.0 | Lineage assignment / clade annotation | optional |
| MMseqs2 | Sequence clustering | optional |
| `rsvg-convert` | SVG-to-PDF export for figures | optional |

**R and Racmacs are not required.** The antigenic cartography code in `src/covevoagent/serology/` is a
Python re-implementation of the Racmacs-style optimisation.

---

## 2. Resources you must obtain yourself

Nothing below is redistributed with this repository. Every link points at the genuine upstream source.

### ESM2-650M base weights (required)

The released checkpoints are LoRA adapters plus head bundles; they do **not** contain the backbone.

**Two head bundles are not in the repository** (`dms_sft_v3_head.pt` 60.4 MB and
`dms_sft_v4_escape_head.pt` 107.9 MB — the larger one exceeds GitHub's per-file limit). Download them
via the links in the "Large files to download" section of [`../README.md`](../README.md), put both in one
directory, verify the SHA-256 values given there, and export:

```bash
export COVEVOAGENT_HEADS=/path/to/that/directory
```

Nothing else needs changing: `resolve_head_path()` finds them automatically, and if it cannot, it says
so and names `COVEVOAGENT_HEADS` in the error.
Download it once:

```bash
huggingface-cli download facebook/esm2_t33_650M_UR50D \
  --local-dir "$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D"
```

- Upstream model id: **`facebook/esm2_t33_650M_UR50D`**
- Upstream licence: **MIT**
- Size: approximately **2.6 GB**
- The authors did **not** redistribute these weights.

The public download-and-checksum path for the base weights was **NOT VERIFIED** end-to-end by us.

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

### The DMS split tables the configs point at — shipped

The released configs read split tables such as `<COVEVOAGENT_DATA>/prepared/dms_v3/dms_v3_train.tsv`.
**These are shipped**, under `data/prepared/` (116 MB, twelve tables). They contain no
GISAID content and are redistributable; `data/prepared/README.md` documents provenance
and hashes. If you prefer to rebuild them from the third-party sources above instead, the
split-generation scripts are shipped too:

```bash
python -m covevoagent.training.prepare_dms_v2_splits
python -m covevoagent.training.prepare_dms_v3_features
python -m covevoagent.training.prepare_dms_v3_features_foldwise
python -m covevoagent.training.split_dms_dataset
```

See [`DATA.md`](DATA.md) for the full expected directory layout and what each table must contain.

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

A real released config (`src/covevoagent/training/configs/dapt_lora_rbd.yaml`) looks like this:

```yaml
experiment:
  name: esm2_650m_rbd_dapt_lora_full_seqid_aligned
  seed: 42
  output_dir: ${OUT}/dapt/rbd_2022
model:
  model_name_or_path: "${ESM2}"
  task: mlm
  bf16: true
  gradient_checkpointing: true
data:
  train_file: ${CACHE}/data_processing/fasta/01_clean_spike_dapt_balanced.fasta
  metadata_file: ${CACHE}/data_processing/tables/04_time_split_table.tsv
  balanced_ids_file: ${CACHE}/data_processing/splits/balanced_ids.txt
  region_target: RBD
```

Configs produced before this release carried absolute paths from the authors' cluster.
`find_legacy_paths(cfg)` reports any such string so you can fix it, and `rewrite_legacy_paths(cfg)`
performs a best-effort re-rooting so that an old file still loads. The **20** released configs contain
**zero** legacy absolute paths — verified.

---

## 6. Check your installation

**Step 1 — paths resolve.**

```bash
python -c "from covevoagent import paths; print(paths.describe_environment())"
```

**Step 2 — every config loads and none carries a legacy path.**

```python
import glob
from covevoagent.config_loader import load_config, find_legacy_paths

bad = 0
for f in sorted(glob.glob("src/covevoagent/training/configs/*.yaml")):
    try:
        legacy = find_legacy_paths(load_config(f))
    except Exception as exc:
        print("FAIL", f, exc); bad += 1; continue
    if legacy:
        print("LEGACY", f, legacy[:3]); bad += 1
print("configs checked:", len(glob.glob("src/covevoagent/training/configs/*.yaml")), "problems:", bad)
```

Expected output on a clean checkout: `configs checked: 20 problems: 0`.

**Step 3 — the backbone is where the code expects it.**

```bash
ls "$COVEVOAGENT_ESM2/config.json" "$COVEVOAGENT_ESM2/model.safetensors"
```

**Step 4 — the reporting layer's offline self-tests** are described in
[`TESTS_AND_LIMITATIONS.md`](TESTS_AND_LIMITATIONS.md). Read that file **before** relying on them: two
known defects currently prevent them from running as shipped.

---

## 7. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `ModuleNotFoundError: No module named 'covevoagent'` | `src/` is not on `PYTHONPATH` (section 4) |
| `ModuleNotFoundError: No module named 'agentkit'` | Known defect in the reporting layer — see [`TESTS_AND_LIMITATIONS.md`](TESTS_AND_LIMITATIONS.md) |
| `Unknown placeholder ${...}` | A config references a placeholder name that is not one of the six in section 5 |
| ESM fails to load, or head shapes mismatch | transformers major version (section 1) |
| `KeyError` on an assay or target name | The head bundles ship fixed vocabularies of 3 assays and 3 targets — see [`MODELS.md`](MODELS.md) |
| CUDA OOM during training | Training was run on 1–4 x H100 80 GB with DeepSpeed ZeRO-2; configs for ZeRO-2/ZeRO-3 ship in `src/covevoagent/training/configs/deepspeed_zero2.json` and `deepspeed_zero3.json` |
