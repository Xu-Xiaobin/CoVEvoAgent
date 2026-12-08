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

Run logs (`*.log`) are **not** included; the JSON reports carry the per-card
outcomes and aggregate metrics.

## Rebuilding the cards

The builders read two private artifacts that are not redistributed here:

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

The evaluation harness lives in `src/covevoagent/reporting/` and requires API
credentials for the four models; those credentials are not included. The
reported JSON files are the frozen outputs used in the manuscript.

## Licence

Code: Apache-2.0 (`../LICENSE`). Reports and documentation: CC BY 4.0
(`../LICENSE-DOCS`). The card text quotes short passages from the authors' own
reports; no GISAID sequence data are included.
