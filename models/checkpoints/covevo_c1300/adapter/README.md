# CoVEvo adapter — `covevo_c1300` (primary model, current manuscript)

LoRA adapter for the **CoVEvo** model: ESM2-650M with domain-adaptive pretraining
(DAPT), then supervised fine-tuning on the CoVEvo (r1c) configuration, which sets the three
label-derived site features to zero, using the validation-selected **step 1300**.

| Property | Value |
|---|---|
| Base model | `facebook/esm2_t33_650M_UR50D` (not redistributed) |
| PEFT type | `LORA`, `r = 8`, `lora_alpha = 16`, `lora_dropout = 0.05` |
| Target modules | `key`, `query`, `value`, `dense` |
| Training run (historical identifier) | `dms_sft_v3_r1c_noprior`, validation step 1300 |
| Adapter weights | `adapter_model.safetensors`, 24,467,904 B, SHA-256 `668bfe91fe600b3fc7a759ed0015c322be97e661af87fb9c958dcd962259485f` |
| Head bundle | `covevo_head.pt`, 63,318,712 B, SHA-256 `b2a6563ca8e7febd785f32a850f8d9174a9872fa331ab7fd364be043e01a08ec` |

The weights are **not** in this repository (they are in the Zenodo deposit). This
directory ships the ESM2 `config.json`, the tokenizer files and
`adapter/adapter_config.json`; the repository uses them with the adapter weights
placed in `adapter/`.

**`adapter_config.json`** (1,060 B, SHA-256
`327c5836111349f8a14f6a63bcd77a074d7ef8693e713af42aaf319348c6e44d`) records
`base_model_name_or_path: facebook/esm2_t33_650M_UR50D`, matching the DAPT and
CoVEvo-escape configs. The loader constructs ESM2 from
`$COVEVOAGENT_MODELS/esm2_t33_650M_UR50D` and passes the model object to PEFT, so the
field is not used to fetch weights; the file matches its SHA-256 in the deposit.

**What this model is.** CoVEvo is trained with the three label-derived site
features (site total escape, site maximum escape, key-escape-site flag) set to zero
(the no-prior condition). It produces per-substitution scores for ACE2 binding, RBD
expression and LY-CoV1404 escape on the Wuhan-Hu-1, BA.1 and BA.2 backgrounds.

**What it is not.** It is not a forecast of variant spread or a calibrated
antigenic-displacement score. The release is positioned for functional triage over
natural sequences only.
