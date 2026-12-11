# C3-real-v3 and C5-real-v6 audit experiments

These two folders contain the 100-card audit experiments reported in the current
manuscript (Results subsection "CoVEvoAgent's deployable reporting layer makes
surveillance briefs traceable"; Fig. 5c–d).

| Folder | Experiment | Cards | Models | Seeds |
|---|---|---|---|---|
| `c3_real_v3/` | Multi-source reasoning over a rendered report plus its machine ledger | 100 (4 batches × 25) | DeepSeek, Qwen3.8-27B, GPT-6 Luna, GPT-6.1 Sol | 3 per model |
| `c5_real_v6/` | Real-error audit: unsupported thresholds and fabricated internal citations | 100 (36 defect, 64 clean) | same four | 3 per model |

## What is included

- `build_c3_v3.py` / `build_c5_v6.py` — card builders; the generated cards and
  evidence files are committed under `data/`.
- `data/*.jsonl` — the exact cards, evidence records and manifests used for the
  reported runs.
- `reports/*.json` — per-condition, per-seed results and summaries.
- `README.md`, `QUALITY.md`, `P1_MODELS.md`, `PROMPT_TUNING.md` — provenance,
  prompt variants and quality notes.
- `PROTOCOL.md` — card design, conditions, decoding, scoring rules and the
  scoring rules the deposit supports.
- `c3_real_v3/run_cards.py` / `c5_real_v6/run_cards.py` — the runners used for
  the reported runs; they default to the cards in this deposit and need API keys.
- `prompts/` — exact prompt templates extracted from those runners.
- `decoding.json` — models and decoding settings (temperature, tokens, seeds).
- `labels/` — reference labels exported from the card ground truth.
- `score_reports.py` — recomputes every published aggregate from the frozen
  per-card records, with no API access.

The JSON reports carry the per-card outcomes and aggregate metrics.

## Rebuilding the cards

The builders read the workspace artifacts below:

- `esm_ft/esm_rbd_dapt/output/agent_batches/` (four real
  batches: `surveillance_report.md`, `risk_rank.json`, `qc_report.json`)
- `Agent/output/real_v2/results.json` (G25 reporting results)

Point `COVEVOAGENT_SOURCE_ROOT` at a workspace that contains both, then run:

```bash
export COVEVOAGENT_SOURCE_ROOT=/path/to/workspace
python experiments/c3_real_v3/build_c3_v3.py
python experiments/c5_real_v6/build_c5_v6.py
```

The scripts default to the repository root; set `COVEVOAGENT_SOURCE_ROOT` to a
workspace containing the internal `esm_ft/` and `Agent/` trees when rebuilding
the cards. The
generated `data/*.jsonl` are already committed, so rebuilding the cards is not
required to inspect the reported runs.

## Evaluating the cards

The reported JSON files are the frozen per-card outputs used in the
manuscript and contain the predictions, reference labels, per-call raw outputs
and usage. `score_reports.py` recomputes the aggregates from them offline:

```bash
python experiments/score_reports.py --strict
```

Re-running the cards uses the bundled runners and API credentials:

```bash
python experiments/c3_real_v3/run_cards.py --provider deepseek --repeats 3
python experiments/c5_real_v6/run_cards.py --provider deepseek --repeats 3
```

DeepSeek is the default provider; Qwen and OpenAI runs use their own
provider adapters.

## Licence

Code: Apache-2.0 (`../LICENSE`). Reports and documentation: CC BY 4.0
(`../docs/LICENSE-DOCS`). The card text quotes short passages from the authors' own
reports; no GISAID sequence data are included.
