# Model artifacts

This repository ships the three released **LoRA adapters**. The two **head bundles** (60.4 MB and
107.9 MB) are not in the repository — they travel in one external deposit together with the largest data
splits, so a single download completes the install. See the "Large files to download" section of
[`../README.md`](../README.md) for the DOI, the per-file SHA-256 values and the placement commands, and
set `COVEVOAGENT_HEADS` to the directory holding the two bundles. All artifacts are **adapters and head
bundles**, not full models: the ESM2-650M backbone they attach to is **not** redistributed and must be
downloaded separately (see [`INSTALL.md`](INSTALL.md)).

| Artifact | Contents | Size | Role |
|---|---|---|---|
| `models/checkpoints/dapt_rbd_2022/` | `adapter_model.safetensors`, `adapter_config.json` | 11.7 MB | LoRA adapter after DAPT. Every SFT stage initialises from it. |
| `models/checkpoints/sft_v3_muteffect_c800/` | `adapter/`, `config.json`, `tokenizer_config.json`, `vocab.txt` — head **not shipped**, download separately | adapter 24.4 MB | **The formal v3 model, checkpoint-800** |
| `models/checkpoints/sft_v4_escape_stageC/` | `adapter/`, `config.json`, `tokenizer_config.json`, `vocab.txt` — head **not shipped**, download separately | adapter 23.3 MB | v4-escape Stage C |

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

## 3. `sft_v3_muteffect_c800` — the formal v3 model

The paired wild-type/mutant encoder with multi-scale fusion and Huber / focal / ranking heads. **This
is the formal published model: checkpoint-800.**

```
sft_v3_muteffect_c800/
├── adapter/                    # LoRA adapter (24.4 MB)
├── (dms_sft_v3_head.pt)        # NOT here -- 60.4 MB, downloaded separately into $COVEVOAGENT_HEADS
│                               # fusion heads + vocabularies + feature statistics
├── config.json                 # ESM2 backbone config
├── tokenizer_config.json
└── vocab.txt
```

### What is inside the head bundle

Inspected directly from the shipped file:

| Key | Contents |
|---|---|
| `heads` | **24 tensors** in **3 head groups**. Each group has a shared trunk plus regression, classification and ranking sub-heads — the multi-scale fusion heads |
| `assay_embedding` | Trained assay embedding table |
| `target_embedding` | Trained target embedding table |
| `assays` | Assay vocabulary: **`ACE2_binding`**, **`LY_CoV1404_escape`**, **`RBD_expression`** |
| `targets` | Target vocabulary: **`Wuhan_Hu_1`**, **`Omicron_BA1`**, **`Omicron_BA2`** |
| `feature_columns` | **14** external feature columns (listed below) |
| `feature_stats` | Normalisation statistics for those columns |
| `thresholds` | Per assay-target binarisation thresholds — 9 entries (3 assays x 3 targets) |
| `_checkpoint` | `checkpoint-800` |

The 14 feature columns, in order:

```
dapt_pllr  raw_esm_pllr  delta_pllr_dapt_minus_raw  delta_charge  delta_hydrophobicity
delta_volume  delta_polarity  is_to_proline  is_to_glycine  is_to_cysteine
is_rbm  is_key_escape_site  site_total_escape  site_max_escape
```

These match `v3.feature_columns` in `src/covevoagent/training/configs/sft_v3_noprior.yaml` exactly, and
the `feature_stats` allow you to normalise new inputs the way training did.

> **Fixed vocabularies.** The assays and targets above are the complete trained vocabularies. A
> mutation scored against an assay or target outside those three names has no trained embedding, and
> the keying in `thresholds` (`<assay>|<target>`) will not match. Extending the vocabulary requires
> retraining, not configuration.

### Loading it

The supported path is the shipped evaluator, which constructs the module, attaches the adapter and
loads the head bundle:

```bash
python -m covevoagent.training.eval_dms_sft_v3 \
  --config src/covevoagent/training/configs/sft_v3_noprior.yaml \
  --model_dir models/checkpoints/sft_v3_muteffect_c800 \
  --output_dir output/verify/v3_c800
```

To inspect the head bundle without a GPU:

```python
import torch

# after downloading the head bundle and setting COVEVOAGENT_HEADS:
from covevoagent.models.model import resolve_head_path, HEAD_V3
head = torch.load(resolve_head_path("models/checkpoints/sft_v3_muteffect_c800", HEAD_V3),
                  map_location="cpu", weights_only=False)
print(head["_checkpoint"])            # checkpoint-800
print(head["assays"])                 # 3 assays
print(head["targets"])                # 3 targets
print(len(head["feature_columns"]))   # 14
print(sorted({k.split(".")[0] for k in head["heads"]}))   # 3 head groups
```

**Verified:** the compact artifact — the adapter plus the head bundle extracted from checkpoint-800 —
reloads into `MutationEffectEncoder` with **0 missing and 0 unexpected keys**.

---

## 4. `sft_v4_escape_stageC` — the v4-escape model

Adds an antibody Fv sequence encoder and cross-attention to the v3 architecture, plus a 7MMO epitope
attention prior, so escape can be predicted conditioned on a specific antibody.

```
sft_v4_escape_stageC/
├── adapter/                          # LoRA adapter (23.3 MB)
├── (dms_sft_v4_escape_head.pt)       # NOT here -- 107.9 MB, downloaded into $COVEVOAGENT_HEADS
│                                     # heads + cross-attention + vocabularies
├── config.json
├── tokenizer_config.json
└── vocab.txt
```

The head bundle carries the same structure as v3 plus a `cross_attn` block (query/key/value/out
projections), and:

| Key | Value in this artifact |
|---|---|
| `feature_columns` | **15** columns — the v3 fourteen plus **`epitope_distance`** |
| `_checkpoint` | `final (global_step 2200; best eval checkpoint 1700)` |

### Known inconsistency — please read

**The released v4-escape head bundle contains no trained `epitope_head.*` tensors.** That is not an
extraction mistake on our side: the training checkpoint never contained them. In the v4-escape
architecture `epitope_head` is computed in the forward pass but is **never added to the loss**, so it
receives no gradient and **cannot affect any output**.

Consequences:

- Reproducing the released v4 numbers is **unaffected** — the released numbers were produced by this
  same forward path.
- Do not read the epitope prior's presence in the architecture as evidence that an epitope head was
  trained. It was not.
- The epitope *distance* is still a real input: it appears as the 15th feature column
  (`epitope_distance`), computed from PDB **7MMO** (bebtelovimab / LY-CoV1404 Fab + Spike S1).

---

## 5. A packaging detail you may need to work around

The `adapter/adapter_config.json` files shipped inside the two SFT artifacts record an absolute
`base_model_name_or_path` pointing at an ESM2 directory on the authors' machine; the DAPT adapter
records the Hugging Face id `facebook/esm2_t33_650M_UR50D` instead.

**Do not edit the scientific content of a released checkpoint file.** The practical workaround, if your
loader honours that field, is to point the loader at your own local ESM2 directory explicitly — for
example by passing the model path from `COVEVOAGENT_ESM2`, or by overriding the base path in code before
attaching the adapter. Reproducing the released numbers does not depend on that string.

---

## 6. What these models are expected to do — the honest summary

Quoting the measured numbers, so that no reader has to discover them later:

| Target | No-prior per-target Spearman rho (three RBD backgrounds) |
|---|---|
| ACE2 binding | 0.7347 / 0.6772 / 0.5846 |
| RBD expression | 0.7208 / 0.7359 / 0.5560 |
| Escape | **0.2235 / 0.1525 / 0.1198** |

| Property | Measured |
|---|---|
| Multi-assay rho of the **raw, unadapted** model on non-SARS-CoV-2 assays | approximately **+0.433** |
| Domain-adaptation gain out of domain | approximately **−0.016** (it does not transfer) |
| Within SARS-CoV-2 RBD, raw model vs monoclonal escape | rho = **+0.011** (n = 778) — essentially zero |

Read together: pretrained ESM2 already carries most of the "naturalness to function" signal, and domain
adaptation adds in-domain value that does **not** transfer to other viruses or to escape. The model is
positioned for **functional triage**, not forecasting. See
[`TESTS_AND_LIMITATIONS.md`](TESTS_AND_LIMITATIONS.md).
