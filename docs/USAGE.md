# Using CoVEvoAgent

A task-oriented guide to the pipeline: how to configure it, train each stage, evaluate it, run the
deployment loop, and use the auditable reporting layer. Every command form below is taken from the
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

cfg = load_config("src/covevoagent/training/configs/sft_v3_muteffect.yaml")
cfg = load_config("src/covevoagent/training/configs/sft_v3_muteffect.yaml",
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

### v3 — paired WT/mutant encoder with multi-scale fusion (the formal model)

Huber regression + focal classification + ranking heads over a paired wild-type/mutant encoder, with an
assay embedding, a target embedding, and 14 external feature columns.

```bash
python -m covevoagent.training.train_dms_sft_v3 \
  --config src/covevoagent/training/configs/sft_v3_muteffect.yaml
```

**The formal published v3 model is checkpoint-800**, released at
`models/checkpoints/sft_v3_muteffect_c800/`. (Earlier checkpoints such as checkpoint-300 appear in some
intermediate results; they are not the formal model.)

Configs: `sft_v3_muteffect.yaml`, `sft_v3_noprior.yaml` (used for the no-prior headline numbers),
`sft_v3_classification.yaml`, `sft_v3_ranksel.yaml`, `sft_v3_multi_antibody.yaml`,
`sft_v3_le2021_06.yaml`, `sft_v3_stageA2.yaml`.

### v4-escape — antibody Fv encoder + cross-attention

Adds an antibody Fv sequence encoder and cross-attention, plus a 7MMO epitope attention prior, so that
escape can be predicted conditioned on a specific antibody.

```bash
python -m covevoagent.training.train_dms_sft_v4_escape \
  --config src/covevoagent/training/configs/sft_v4_escape_stageC.yaml
```

Configs: `sft_v4_escape_stageC.yaml`, `stageC2`, `stageD3`, `stageD4`, `stageE`. The released artifact
is **Stage C**, at `models/checkpoints/sft_v4_escape_stageC/`.

> **Known inconsistency.** The released v4-escape head bundle contains no trained `epitope_head.*`
> tensors, because the training checkpoint never contained them: `epitope_head` is computed in the
> forward pass but is never added to the loss, so it cannot affect any output. Reproducing the released
> v4 numbers is unaffected. See [`MODELS.md`](MODELS.md).

A smoke-scale config for a fast end-to-end check of the training path is provided:
`sft_smoke.yaml`.

---

## 4. Evaluation

Independent evaluators, calibration and leakage checks live in `src/covevoagent/evaluation/` and
`src/covevoagent/training/`.

```bash
# Independent evaluator for the formal v3 model
python -m covevoagent.training.eval_dms_sft_v3 \
  --config  src/covevoagent/training/configs/sft_v3_noprior.yaml \
  --model_dir models/checkpoints/sft_v3_muteffect_c800 \
  --output_dir output/verify/v3_c800

# Same shape for v2 and v4-escape
python -m covevoagent.training.eval_dms_sft_v2   --config <cfg> --model_dir <dir> --output_dir <dir>
python -m covevoagent.training.eval_dms_sft_v4_escape --config <cfg> --model_dir <dir> --output_dir <dir>
```

| Script | What it does |
|---|---|
| `evaluation/eval_v3_checkpoints.py`, `evaluation/eval_v4_checkpoints.py` | Sweep checkpoints and compare them |
| `evaluation/conformal_calibration.py` | Split-conformal calibration of the interval estimates |
| `evaluation/within_target_metrics.py` | Per-target metrics rather than pooled ones |
| `evaluation/feature_ablation.py` | Ablate the external feature columns |
| `evaluation/score_dms_pllr.py` | Score DMS substitution tables with the PLLR readout |
| `evaluation/prepare_lockbox.py` | Build a lockbox split (audit it before trusting it — see [`DATA.md`](DATA.md)) |
| `training/eval_mlm_perplexity.py` | Masked-LM perplexity before/after DAPT |

**Report per-target numbers, not pooled ones.** The pooled multi-assay figure is dominated by the
easiest target; the per-target no-prior numbers (approximately 0.224 / 0.153 / 0.120 for the three RBD
backgrounds on the escape target) are the honest view of the weak target.

---

## 5. The deployment loop

`src/covevoagent/surveillance/surveillance_loop.py` is a five-verb CLI: **ingest, score, rank,
calibrate, replay**. The loop is deterministic and resumable from its own outputs.

```bash
# 1. ingest a batch: FASTA + metadata -> a manifest, with QC counters
python -m covevoagent.surveillance.surveillance_loop ingest \
  --fasta batch.fasta --metadata metadata.tsv --outdir output/batch_demo

# 2. score the batch's mutations
python -m covevoagent.surveillance.surveillance_loop score \
  --manifest output/batch_demo/manifest.json --outdir output/batch_demo \
  --batch-size 32 --escape-channel v3

# 3. rank by composite risk -> risk_rank.json
python -m covevoagent.surveillance.surveillance_loop rank \
  --scores   output/batch_demo/scores.json \
  --manifest output/batch_demo/manifest.json --outdir output/batch_demo \
  --escape-channel v3

# 4. calibrate / 5. replay (CPU, no GPU)
python -m covevoagent.surveillance.surveillance_loop calibrate --outdir output/batch_demo
python -m covevoagent.surveillance.surveillance_loop replay    --outdir output/batch_demo
```

### Flags that matter

| Flag | Verb | Meaning |
|---|---|---|
| `--limit N` | `ingest`, `score` | Process only the first N records (smoke runs) |
| `--batch-size N` | `score` | Scoring batch size (default 32) |
| `--escape-channel v3` | `score`, `rank` | The declared escape channel (default) |
| `--escape-channel v4:<target>` | `score`, `rank` | Use the v4-escape model for one target; `<target>` is one of `Wuhan_Hu_1`, `Omicron_BA1`, `Omicron_BA2` |
| `--v4-target <target>` | `score`, `rank` | Legacy alias for `--escape-channel v4:<target>` |
| `--as-of YYYY-MM-DD` | `rank` | Information boundary for the frequency series; defaults to the batch manifest's maximum `collection_date`. Frequencies are truncated at this date. |
| `--allow-future` | `rank` | Do **not** truncate the frequency series. For replaying old artifacts only; the resulting frequencies are not batch-date information. |
| `--uncertainty <json>` | `rank` | Optional `{mutation: {mean, std}}` file folded into ranking |

**Two disciplines are enforced in code, and you should keep them:**

1. **Declare the escape channel.** Mixing the v3 and v4 channels in one ranking is refused; if the
   declared channel names a column that does not exist, `rank` errors instead of silently degrading.
2. **Respect the information boundary.** Use `--as-of` so that no frequency value from the future of
   the batch leaks into the ranking. `--allow-future` exists only to reproduce artifacts that were
   produced before this guard existed, and the frequencies it yields must not be presented as
   batch-date information.

### What the output is for

`risk_rank.json` is a **machine-readable** artifact: a ranked list of mutations with their scores,
component contributions, coverage/provenance fields, and the declared escape channel. It is designed to
be consumed by the reporting layer (section 6) and by any downstream tooling you write.

### What the output is **not** for

The measured evidence does not support reading this ranking as a forecast of what will spread:

- On the rare cohort, the model's Spearman rho against realised frequency gain was
  **+0.057 / +0.005 / +0.025 / +0.152** across four origins, while a plain 8-week growth-rate baseline
  scored **0.551 / 0.489 / 0.533 / 0.406**. The model loses to trivial baselines.
- Hit rate on truly out-of-universe mutations is approximately **0**.
- A **one-year-stale carry-forward baseline still beats the model** (rho 0.592 vs 0.292; paired
  delta-rho = −0.297, 95% CI [−0.398, −0.190]).

Position this loop as **functional triage**: "these mutations look functionally unusual, worth review".
Do not position it as emergence prediction. Details in
[`TESTS_AND_LIMITATIONS.md`](TESTS_AND_LIMITATIONS.md).

---

## 6. The auditable reporting layer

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
python -m covevoagent.reporting.smoke_mock

# Regression checks for the evaluation harness (no key needed)
python -m covevoagent.reporting.tests_regression

# A real experiment: conditions x batches x seeds
python -m covevoagent.reporting.run_experiment \
  --provider deepseek --conditions template,unguarded,guarded \
  --seeds 3 --batch-dir output/batch_demo --out real_run
```

Other entry points: `reporting/run_toolset_ab.py` (tool-set ablation),
`reporting/make_review_pack.py` (blind-review pack), `reporting/make_batches.py`,
`reporting/analyze_run.py`, `reporting/check_key.py`.

> **Two known defects block these as shipped.** The reporting modules import a package name
> (`agentkit`) that does not match the released layout (`covevoagent.reporting`), and two self-test
> scripts carry a hard-coded batch directory from the authors' machine. Both are documented in
> [`TESTS_AND_LIMITATIONS.md`](TESTS_AND_LIMITATIONS.md) and the offline mock path was therefore
> **NOT VERIFIED** in this release environment.

### What the guards do and do not buy you

They buy **auditability and abstention discipline** — every number traceable, and a refusal to answer
when no tool supports an answer. They do **not** buy accuracy, and the layer's usefulness has **not**
been human-evaluated: its agreement study has an unfilled gold-standard template, so no agreement
number exists.

---

## 7. Scheduler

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

## 8. Orchestration and declared policies

`src/covevoagent/orchestration/` records *why* each ingest decision was taken, so the pipeline can be
audited rather than trusted.

```bash
python -m covevoagent.orchestration.verify_policies
python -m covevoagent.orchestration.test_declared_policies
```

| Module | Purpose |
|---|---|
| `decision_spec.py` | Registry of ingest gates: default action, alternatives, evidence field, consequence |
| `decision_ledger.py` | Rebuilds the counts a batch's QC report claims, and shows the residual |
| `plan_batch.py` | LLM-assisted batch planning (needs an API key) |
| `attach_measurements.py`, `measure_extraction_gate.py`, `measure_target_gate.py` | Attach measured outcomes to declared gates |

---

## 9. Benchmarks and serology

```bash
python -m covevoagent.benchmark.threestage_comparison     # raw ESM2 vs DAPT vs SFT ladder
python -m covevoagent.benchmark.proteingym_pllr           # ProteinGym zero-shot
python -m covevoagent.serology.build_antigenic_map        # antigenic cartography (pure Python)
```

`src/covevoagent/benchmark/` also holds the cross-antigen panels (`cross_antigen_*.py`),
feature attribution, rare-beneficial recall and VOC hit-rate code. `src/covevoagent/serology/` holds the
cartography stack and the serum/antibody analyses. **R and Racmacs are not required** for any of it.

---

## 10. Figures

```bash
cd manuscript/figures
python make_fig1.py    # then make_fig2.py, make_fig3.py, make_fig4.py, make_fig5.py, make_figS11.py
```

No GPU is needed. The scripts read frozen per-panel CSVs from `manuscript/figures/data/`
(`v3_panels/`, `v4_panels/`, plus `v3_extra/` and `v4_extra/` holding byte-identical copies of the
upstream result JSONs). `figstyle.py` provides the layout helpers and the overlap/tick self-checks.

> These are **draft renderings for layout checking, not final art**. The version of record for the
> manuscript figures went through an illustrator, so re-running these scripts will **not** byte-match
> the submitted PDFs. The numerical record is the per-panel CSVs.

---

## 11. End-to-end order of operations

1. Install and point the environment variables at your data ([`INSTALL.md`](INSTALL.md)).
2. Obtain ESM2-650M and a GISAID export ([`DATA.md`](DATA.md)).
3. Run data-preparation steps 1–7; rebuild the DMS split tables from their third-party sources.
4. Optionally retrain DAPT; otherwise start from `models/checkpoints/dapt_rbd_2022/`.
5. Optionally retrain SFT v3; otherwise start from `models/checkpoints/sft_v3_muteffect_c800/`.
6. Evaluate, per target, with `eval_dms_sft_v3` and `conformal_calibration`.
7. Run the deployment loop on a batch to produce `risk_rank.json`.
8. Optionally run the reporting layer over that batch (needs an API key).
9. Regenerate the figures from the frozen panel CSVs.
