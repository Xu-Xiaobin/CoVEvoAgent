# Using CoVEvoAgent

A task-oriented guide to the pipeline: how to configure it, train each stage, evaluate it, and use
the traceable reporting layer. Every command form below is taken from the
released argument parsers.

Throughout, this assumes:

```bash
export PYTHONPATH=/path/to/CoVEvoAgent_public/src:$PYTHONPATH
export COVEVOAGENT_ROOT=/path/to/CoVEvoAgent_public
```

For environment variables, external tools and the base weights, see [`INSTALL.md`](INSTALL.md). For the
data layout the configs expect, see [`DATA.md`](DATA.md).

---

## 1. How configuration works

Configs are plain YAML under `src/covevoagent/training/configs/` (**20** released). They contain
`${VAR}` placeholders rather than absolute paths; `load_config()` expands them and then applies any
`key=value` overrides you pass on the command line.

```python
from covevoagent.config_loader import load_config, find_legacy_paths

cfg = load_config("src/covevoagent/training/configs/covevo_muteffect.yaml")
cfg = load_config("src/covevoagent/training/configs/covevo_muteffect.yaml",
                  overrides=["training.learning_rate=5e-5", "experiment.seed=7"])
assert find_legacy_paths(cfg) == []   # expected on every released config
```

Overrides use dotted paths into the YAML tree and are applied with a deep update. Every training script
accepts `--config` plus an optional `--override KEY=VALUE ...`, so you rarely need to edit a YAML file.
The released configs contain **zero** legacy absolute paths — verified.

---

## 2. Stage 1 — DAPT (LoRA masked-language-model domain adaptation)

Adapts ESM2-650M to the SARS-CoV-2 RBD sequence distribution. Released recipe: LoRA with
**r = 8**, **alpha = 16**, target modules **q / k / v / dense**, approximately **0.93%** trainable
parameters, **8,000** steps.

```bash
python -m covevoagent.training.train_dapt_lora \
  --config src/covevoagent/training/configs/dapt_lora_rbd.yaml \
  --max_steps 8000 \
  --deepspeed_config src/covevoagent/training/configs/deepspeed_zero2.json
```

Useful flags: `--max_steps`, `--per_device_train_batch_size`, `--per_device_eval_batch_size`,
`--resume_from_checkpoint`, `--deepspeed_config`, `--adapter_path`, `--override`.

Related configs: `dapt_lora_rbd_early.yaml`, `dapt_lora_rbd_le2021_06.yaml`,
`dapt_lora_spike_full.yaml`.

The released adapter is `models/checkpoints/dapt_rbd_2022/` and is the initialisation point for every
SFT stage.

---

## 3. Stage 2 — DMS supervised fine-tuning

Three variants share the same entry-point shape (`--config`, `--override`).

### v2 — multi-assay regression

```bash
python -m covevoagent.training.train_dms_sft_v2 \
  --config src/covevoagent/training/configs/sft_v2_from_dapt.yaml
```

Configs: `sft_v2_from_dapt.yaml`, `sft_v2_from_raw.yaml`, `sft_v2_position_noextreme.yaml`.

### CoVEvo — paired WT/mutant encoder with multi-scale fusion (the primary model line)

Huber regression + focal classification + ranking heads over a paired wild-type/mutant encoder, with an
assay embedding, a target embedding, and 14 external feature columns.

```bash
python -m covevoagent.training.train_covevo \
  --config src/covevoagent/training/configs/covevo_muteffect.yaml
```

**The primary model is CoVEvo**, released at `models/checkpoints/covevo_c1300/`
(the r1c no-prior primary run, validation step 1300). The prior-assisted checkpoint-800 model is
**CoVEvo-prior**; it is not in this repository, and its weights are in the v1.0.0 deposit only.
Earlier checkpoints such as checkpoint-300 are not released.

Configs: `covevo_muteffect.yaml`, `covevo_primary.yaml` (used for the no-prior headline numbers),
`covevo_classification.yaml`, `covevo_ranksel.yaml`, `covevo_multi_antibody.yaml`,
`covevo_le2021_06.yaml`, `covevo_stageA2.yaml`.

### CoVEvo-escape — antibody Fv encoder + cross-attention

Adds an antibody Fv sequence encoder and cross-attention, plus a 7MMO epitope attention prior, so that
escape can be predicted conditioned on a specific antibody.

```bash
python -m covevoagent.training.train_covevo_escape \
  --config src/covevoagent/training/configs/covevo_escape_stageC.yaml
```

Configs: `covevo_escape_stageC.yaml`, `stageC2`, `stageD3`, `stageD4`, `stageE`. The released artifact
is **Stage C**, at `models/checkpoints/covevo_escape_stageC/`.

> **Known inconsistency.** The released CoVEvo-escape head bundle contains no trained `epitope_head.*`
> tensors, because the training checkpoint never contained them: `epitope_head` is computed in the
> forward pass but is never added to the loss, so it cannot affect any output. Reproducing the released
> CoVEvo-escape numbers is unaffected. See [`MODELS.md`](MODELS.md).

A smoke-scale config for a fast end-to-end check of the training path is provided:
`sft_smoke.yaml`.

---

## 4. Evaluation

Independent evaluators, calibration and leakage checks live in `src/covevoagent/evaluation/` and
`src/covevoagent/training/`.

```bash
# Independent evaluator for the primary CoVEvo model
python -m covevoagent.training.eval_covevo \
  --config  src/covevoagent/training/configs/covevo_primary.yaml \
  --model_dir models/checkpoints/covevo_c1300 \
  --output_dir output/verify/covevo_c1300

# Same shape for v2 and CoVEvo-escape
python -m covevoagent.training.eval_dms_sft_v2   --config <cfg> --model_dir <dir> --output_dir <dir>
python -m covevoagent.training.eval_covevo_escape --config <cfg> --model_dir <dir> --output_dir <dir>
```

| Script | What it does |
|---|---|
| `evaluation/eval_covevo_checkpoints.py`, `evaluation/eval_covevo_escape_checkpoints.py` | Sweep checkpoints and compare them |
| `evaluation/conformal_calibration.py` | Split-conformal calibration of the interval estimates |
| `evaluation/within_target_metrics.py` | Per-target metrics rather than pooled ones |
| `evaluation/feature_ablation.py` | Ablate the external feature columns |
| `evaluation/score_dms_pllr.py` | Score DMS substitution tables with the PLLR readout |
| `evaluation/prepare_lockbox.py` | Build a lockbox split (audit it before trusting it — see [`DATA.md`](DATA.md)) |
| `training/eval_mlm_perplexity.py` | Masked-LM perplexity before/after DAPT |

**Report per-target numbers, not pooled ones.** The pooled multi-assay figure is dominated by the
easiest target; the per-target no-prior numbers (approximately 0.224 / 0.153 / 0.120 for the three RBD
backgrounds on the escape target) are the honest view of the weak target.

### Minimal batch loop

`covevoagent.surveillance.minimal_loop` is the supported manifest → score → rank path. It is
deliberately narrower than the historical GISAID loop: no ingest, no batch slicing, no frequency
series, no VOC context and no calibrate/replay commands.

Required inputs:

- a TSV manifest with a `mutations` column (`;`-separated substitutions in Spike 1-based coordinates);
- a reference full Spike FASTA or a 223-aa Wuhan-Hu-1 RBD sequence;
- `data/prepared/dms_v3/dms_v3_train.tsv` (from the Zenodo deposit) for label normalization;
- the primary adapter and head bundle.

```bash
python -m covevoagent.surveillance.minimal_loop score \
  --manifest path/to/batch_manifest.tsv \
  --reference path/to/reference_spike.fasta \
  --outdir output/batch_demo

python -m covevoagent.surveillance.minimal_loop rank \
  --scores output/batch_demo/scores.tsv \
  --manifest path/to/batch_manifest.tsv \
  --outdir output/batch_demo
```

The outputs are consumed by the reporting layer:

```text
scores.tsv  risk_rank.json  qc_report.json  surveillance_report.md  escape_channel.json
```

The rank is batch-relative (z scores within the supplied batch); it is **not** a calibrated
population-risk score and does not reproduce the historical GISAID/frequency/VOC ranking.

---

## 5. The traceable reporting layer

`src/covevoagent/reporting/` turns a scored batch into a human-readable brief under one hard rule:
**the LLM never invents a number.** Every figure in a brief must come from a tool call, and every tool
call records its source file and JSON field, so the brief is machine-auditable. A ledger refuses values
that no tool returned, and the agent abstains rather than guessing.

### Configuration

The provider reads a `.env` file (by default `src/covevoagent/.env`; override the location with
`COVEVOAGENT_ENV`), or the process environment. A tracked template with empty values ships at
`src/covevoagent/reporting/.env.example`.
**Use placeholders until you substitute your own credentials:**

```bash
# src/covevoagent/.env  — never commit this file
DEEPSEEK_API_KEY=YOUR_API_KEY_HERE
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

| Variable | Default | Meaning |
|---|---|---|
| `DEEPSEEK_API_KEY` | (none) | Your API key. Required for live runs. |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Model name sent to the endpoint |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | Base URL of the endpoint |

Any **OpenAI-compatible** endpoint works if the code path supports it, by pointing
`DEEPSEEK_BASE_URL` at it. The offline mock provider needs **no key at all**.

> **Never commit a real key.** No key material appears anywhere in this repository, and none should be
> added. Keep `.env` out of version control.

### Running it

```bash
# Offline, no key: the mock provider deliberately emits one number no tool returned,
# so the faithfulness metric must catch exactly that number.
# Point COVEVOAGENT_BATCH_DIR at a batch directory containing
# risk_rank.json, qc_report.json, scores.tsv and surveillance_report.md.
export COVEVOAGENT_BATCH_DIR=/path/to/batch
python -m covevoagent.reporting.smoke_mock

# A real experiment: conditions x batches x seeds
python -m covevoagent.reporting.run_experiment \
  --provider deepseek --conditions template,unguarded,guarded \
  --seeds 3 --batch-dir output/batch_demo --out real_run
```

Other entry points: `reporting/run_toolset_ab.py` (tool-set ablation),
`reporting/make_review_pack.py` (blind-review pack), `reporting/make_batches.py`,
`reporting/analyze_run.py`, `reporting/check_key.py`.

> **Runtime note.** The reporting layer needs a scored batch directory; live providers also need an
> API key, while the offline mock path needs no key. The released modules import
> `covevoagent.reporting`; the old `agentkit` package name is not required.

### What the guards do and do not buy you

They buy **auditability and abstention discipline** — every number traceable, and a refusal to answer
when no tool supports an answer. They do **not** buy accuracy, and the layer's usefulness has **not**
been human-evaluated: its agreement study has an unfilled gold-standard template, so no agreement
number exists.

---

## 6. Scheduler

`src/covevoagent/scheduler/schedule.py` is tick-based: each invocation is one tick, it is idempotent,
and it can be driven by cron or run in a loop. It requires no daemon and **installs no service**.

```bash
python -m covevoagent.scheduler.schedule status      # cadences, last runs, what is due, queue length
python -m covevoagent.scheduler.schedule tick        # run everything due (idempotent; no-op if nothing is due)
python -m covevoagent.scheduler.schedule tick --dry-run --now 2026-08-01T00:00:00Z
python -m covevoagent.scheduler.schedule serve --interval-minutes 360
python -m covevoagent.scheduler.schedule cron-line   # print the line for an operator to install
python -m covevoagent.scheduler.test_scheduler       # self-checks, on temporary state
```

Task cadences and trigger parameters live in `src/covevoagent/scheduler/registry.json`, described in
`src/covevoagent/scheduler/EXECUTION.md`. Scheduled tasks are **measurements**: they do not submit GPU
work and do not score sequences themselves. Alarms are the only entry point that can trigger a batch,
they use hysteresis, and they never score.

---

## 7. Benchmarks and serology

```bash
python -m covevoagent.benchmark.threestage_comparison     # raw ESM2 vs DAPT vs SFT ladder
python -m covevoagent.benchmark.proteingym_pllr           # ProteinGym zero-shot
python -m covevoagent.serology.build_antigenic_map        # antigenic cartography (pure Python)
```

`src/covevoagent/benchmark/` also holds the cross-antigen panels (`cross_antigen_*.py`),
feature attribution, rare-beneficial recall and VOC hit-rate code. `src/covevoagent/serology/` holds the
cartography stack and the serum/antibody analyses. **R and Racmacs are not required** for any of it.

---

## 8. Figures

The per-panel source data for Figs. 1--5 are provided with the manuscript as Supplementary Source Data
(`Source_Data.xlsx`). They are not shipped in this repository, and the final artwork is not generated
from this repository.

---

## 9. End-to-end order of operations

1. Install and set the environment variables ([`INSTALL.md`](INSTALL.md)).
2. Obtain ESM2-650M and a GISAID export; prepare the data ([`DATA.md`](DATA.md)).
3. Retrain DAPT/CoVEvo, or start from `models/checkpoints/`.
4. Evaluate with `eval_covevo` and, for a user-supplied batch, run the minimal score/rank loop.
5. Optionally run the reporting layer.
