# Model artifacts

This repository ships the checkpoint **directories** (ESM2 config, tokenizer, adapter config) for the
three released LoRA adapters. The **adapter weights** and the two **head bundles** (63.3 MB and 107.9 MB)
travel in the external deposit together with the largest data splits, so one download completes the
install. See "Data and models" in [`../README.md`](../README.md) for the DOI and placement commands,
and the deposit's `MANIFEST.tsv` for the per-file SHA-256 values; set `COVEVOAGENT_HEADS` to the
directory holding the two bundles. All artifacts are **adapters and head bundles**, not full models: the ESM2-650M backbone
they attach to is **not** redistributed and must be downloaded separately (see
[`INSTALL.md`](INSTALL.md)).

| Artifact | Contents | Size | Role |
|---|---|---|---|
| `models/checkpoints/dapt_rbd_2022/` | `config.json`, `adapter_config.json` — adapter weights **not shipped** | adapter 11.7 MB | LoRA adapter after DAPT. Every SFT stage initialises from it. |
| `models/checkpoints/covevo_c1300/` | `adapter/` (config + model card), `config.json`, `tokenizer_config.json`, `vocab.txt` — head **not shipped** | adapter 24.4 MB | **Primary CoVEvo model, validation step 1300** |
| `models/checkpoints/covevo_escape_stageC/` | `adapter/`, `config.json`, `tokenizer_config.json`, `vocab.txt` — head **not shipped**, download separately | adapter 23.3 MB | CoVEvo-escape Stage C |

---

## 1. Base model (not shipped)

| Property | Value |
|---|---|
| Model id | `facebook/esm2_t33_650M_UR50D` |
| Upstream licence | MIT |
| Size | approximately 2.6 GB |
| Expected location | `<COVEVOAGENT_MODELS>/esm2_t33_650M_UR50D` (override with `COVEVOAGENT_ESM2`) |
| **SHA-256 of `model.safetensors`** | **`a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0`** (2,609,506,392 bytes) |
| SHA-256 of `pytorch_model.bin` | `c874668852c7275a159e2c7ceb6069671d7b1ba2c7b52f59600b34ce0f721008` (2,609,621,831 bytes) |
| Revision the authors used | `08e4846e537177426273712802403f7ba8261b6c` |

Both hashes above were verified against the Hugging Face download cache's recorded
expectation (which stores the upstream LFS object hash), not merely computed
locally. Check your own download with:

```bash
sha256sum "$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D/model.safetensors"
# expect a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0
```

Only `model.safetensors` is needed; `pytorch_model.bin` and `tf_model.h5` are the
same weights in other formats and can be skipped when downloading.

```bash
huggingface-cli download facebook/esm2_t33_650M_UR50D \
  --local-dir "$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D"
```

The authors did **not** redistribute these weights. The hashes above pin the exact
bytes the released checkpoints were trained against, so a fresh download is
verifiable rather than merely probable.

---

## 2. `dapt_rbd_2022` — the DAPT LoRA adapter

The adapter produced by stage 1, and the initialisation point for every SFT stage.

Verified from the shipped `adapter_config.json`:

| Setting | Value |
|---|---|
| PEFT type | `LORA` |
| Rank `r` | **8** |
| `lora_alpha` | **16** |
| `lora_dropout` | 0.05 |
| Target modules | **`key`, `query`, `dense`, `value`** (q / k / v / dense) |
| `task_type` | `FEATURE_EXTRACTION` |
| `base_model_name_or_path` | `facebook/esm2_t33_650M_UR50D` |
| PEFT version recorded | 0.19.1 |

The released recipe used approximately **0.93%** trainable parameters over **8,000** steps, and the
adapter is initialised by the SFT configs through `lora.init_adapter_path`.

Alternative DAPT configs are shipped for sensitivity analyses (`dapt_lora_rbd_early.yaml`,
`dapt_lora_rbd_le2021_06.yaml`, `dapt_lora_spike_full.yaml`); their adapters are not part of this
release. A fourth alternative, `dapt_lora_rbd_prefix_only.yaml`, was **removed on 2026-09-21**: it
pointed at a data path that is a 0-byte file rather than a directory in the authors' workspace, so it
could never run, and no launcher or recorded run ever referenced it.

---

## 3. `covevo_c1300` — the CoVEvo model

The paired wild-type/mutant encoder with multi-scale fusion and Huber / focal / ranking heads.
**This is the primary model of the current manuscript: the CoVEvo r1c run, trained with the three label-derived site features set to zero,
validation-selected at step 1300.** The prior-assisted checkpoint-800 model is **CoVEvo-prior**; it is not in this
repository, and its adapter and head are available only in the v1.0.0 deposit (there under the
historical name `sft_v3_muteffect_c800/`; adapter `db3da822…`, head `a3283d45…`).

```
covevo_c1300/
├── adapter/                    # adapter_config.json + model card; weights in the deposit (24.4 MB)
├── (covevo_head.pt)        # NOT here -- 63.3 MB, downloaded separately into $COVEVOAGENT_HEADS
├── config.json                 # ESM2 backbone config
├── tokenizer_config.json
└── vocab.txt
```

| Property | Value |
|---|---|
| Legacy run identifier (historical) / selection | `dms_sft_v3_r1c_noprior`, validation step **1300** |
| Adapter bytes / SHA-256 | 24,467,904 / `668bfe91fe600b3fc7a759ed0015c322be97e661af87fb9c958dcd962259485f` |
| Head bytes / SHA-256 | 63,318,712 / `b2a6563ca8e7febd785f32a850f8d9174a9872fa331ab7fd364be043e01a08ec` |
| Resume / evaluation config | `covevo_primary.yaml` |

### What is inside the head bundle

Inspected from the shipped v1.1 file:

| Key | Contents |
|---|---|
| `heads` | **24 tensors** in **3 head groups**. Each group has a shared trunk plus regression, classification and ranking sub-heads |
| `assay_embedding` | Trained assay embedding table |
| `target_embedding` | Trained target embedding table |
| `assays` | Assay vocabulary: **`ACE2_binding`**, **`LY_CoV1404_escape`**, **`RBD_expression`** |
| `targets` | Target vocabulary: **`Wuhan_Hu_1`**, **`Omicron_BA1`**, **`Omicron_BA2`** |
| `feature_columns` | **14** external feature columns (listed below) |
| `feature_stats` | Normalisation statistics for those columns |
| `thresholds` | Per assay-target binarisation thresholds — 9 entries (3 assays x 3 targets) |

The v1.1 head has **no `_checkpoint` metadata key**. The step is identified by the deposit
manifest and by the adapter/head hashes; do not infer it from a directory name.

The 14 feature columns, in order:

```
dapt_pllr  raw_esm_pllr  delta_pllr_dapt_minus_raw  delta_charge  delta_hydrophobicity
delta_volume  delta_polarity  is_to_proline  is_to_glycine  is_to_cysteine
is_rbm  is_key_escape_site  site_total_escape  site_max_escape
```

These match `covevo.feature_columns` in `src/covevoagent/training/configs/covevo_primary.yaml` exactly, and
the `feature_stats` allow you to normalise new inputs the way training did.

> **Fixed vocabularies.** The assays and targets above are the complete trained vocabularies. A
> mutation scored against an assay or target outside those three names has no trained embedding.

### Loading it

```bash
python -m covevoagent.training.eval_covevo   --config src/covevoagent/training/configs/covevo_primary.yaml   --model_dir models/checkpoints/covevo_c1300   --output_dir output/verify/covevo_c1300
```

To inspect the head bundle without a GPU:

```python
import torch

# after downloading the head bundle and setting COVEVOAGENT_HEADS:
from covevoagent.models.model import resolve_head_path, HEAD_COVEVO
head = torch.load(resolve_head_path("models/checkpoints/covevo_c1300", HEAD_COVEVO),
                  map_location="cpu", weights_only=False)
print(head["assays"])                 # 3 assays
print(head["targets"])                # 3 targets
print(len(head["feature_columns"]))   # 14
print(sorted({k.split(".")[0] for k in head["heads"]}))   # 3 head groups
```

**Verified:** the v1.1 package (adapter + head) was run through the independent evaluator and
the classification evaluator and reproduces the manuscript values — binding
0.7346/0.6770/0.5847, expression 0.7208/0.7359/0.5561, escape 0.2245/0.1528/0.1199; AUC
0.773/0.810 (see the authors' `VERIFY_v1.1.md`). The 0-missing/0-unexpected key check was run
on the v1.0 checkpoint-800 bundle; it has not been repeated on the v1.1 file.

---

## 4. `covevo_escape_stageC` — the CoVEvo-escape model

Adds an antibody Fv sequence encoder and cross-attention to the CoVEvo architecture, plus a 7MMO epitope
attention prior, so escape can be predicted conditioned on a specific antibody.

```
covevo_escape_stageC/
├── adapter/                          # LoRA adapter (23.3 MB)
├── (covevo_escape_head.pt)       # NOT here -- 107.9 MB, downloaded into $COVEVOAGENT_HEADS
│                                     # heads + cross-attention + vocabularies
├── config.json
├── tokenizer_config.json
└── vocab.txt
```

The head bundle carries the same structure as CoVEvo plus a `cross_attn` block (query/key/value/out
projections), and:

| Key | Value in this artifact |
|---|---|
| `feature_columns` | **15** columns — the CoVEvo fourteen plus **`epitope_distance`** |
| `_checkpoint` | `final (global_step 2200; best eval checkpoint 1700)` |

### Known inconsistency — please read

**The released CoVEvo-escape head bundle contains no trained `epitope_head.*` tensors.** That is not an
extraction mistake on our side: the training checkpoint never contained them. In the CoVEvo-escape
architecture `epitope_head` is computed in the forward pass but is **never added to the loss**, so it
receives no gradient and **cannot affect any output**.

Consequences:

- Reproducing the released CoVEvo-escape numbers is **unaffected** — the released numbers were produced by this
  same forward path.
- Do not read the epitope prior's presence in the architecture as evidence that an epitope head was
  trained. It was not.
- The epitope *distance* is still a real input: it appears as the 15th feature column
  (`epitope_distance`), computed from PDB **7MMO** (bebtelovimab / LY-CoV1404 Fab + Spike S1).

---

## 5. Note on the v1.0.0 adapter config

In v1.0.0, the released `adapter/adapter_config.json` recorded an absolute `base_model_name_or_path`.
v1.1 normalizes it to `facebook/esm2_t33_650M_UR50D` (1,060 B, SHA-256 `327c5836…`). If you use
v1.0.0, pass your local ESM2 path explicitly (e.g. from `COVEVOAGENT_ESM2`); do not edit released
checkpoint files. Reproducing the released numbers does not depend on that string.

---

## 6. Scope

The models are for **functional triage**, not forecasting. Primary per-target Spearman rho is
0.7346/0.6770/0.5847 (binding), 0.7208/0.7359/0.5561 (expression) and 0.2245/0.1528/0.1199 (escape).
Domain adaptation adds in-domain signal but does not transfer out of domain.
