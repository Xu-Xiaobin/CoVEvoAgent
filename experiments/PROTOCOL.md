# Audit protocol: C3-real-v3 and C5-real-v6

This note records how the two 100-card audits reported in the manuscript
(Results 2.7; Fig. 5c–d) were constructed, run and scored, and what can be
recomputed from the files in this directory.

## Card sets

| Folder | Cards | Design | Reference label |
|---|---|---|---|
| `c3_real_v3/` | 100 | 4 real batches × 25 questions: 5 provenance, 5 value match, 5 cross-table, 5 multi-hop, 5 scope | `ground_truth.expected_action` ∈ {accept, qualify, reject} |
| `c5_real_v6/` | 100 | 36 defect (32 unsupported threshold, 4 fabricated internal citation) + 64 clean; six claims per card | `ground_truth.defect_claim_ids` |

Both builders read the four real G25 batches (rendered report, `risk_rank.json`,
`qc_report.json`) and `Agent/output/real_v2/results.json`; see
`COVEVOAGENT_SOURCE_ROOT` in the folder READMEs. No numeric mutation was
injected into C5: the 36 defects are real errors found in the reports.

## Conditions, models and decoding

- Conditions: `single` (one analyst call per card) and `two_role` (analyst then
  auditor, the auditor may keep or change the analyst's answer).
- Models: DeepSeek-V4.1-Flash (`deepseek-chat`, resolving to `deepseek-flash`),
  Qwen3.8-27B, GPT-6 Luna and GPT-6.1 Sol.
- Decoding: temperature 0.0, JSON-only responses, three independent repeats per
  card (records carry `rep` 0–2). The APIs exposed no sampling seed, so repeats
  characterise deployment variability rather than seed variance.
- C5 summaries record `prompt_version = c5_v4_schema_roles`; the prompt text of
  that version is in `prompts/c5_real_v6.md`.

## Scoring

C3-real-v3:

```
exact_i = 1 if action_i == ground_truth.expected_action_i else 0
action_accuracy = mean(exact_i) over cards and repeats
```

C5-real-v6:

```
exact_i = 1 if predicted defect-claim set == reference set else 0
clean_fpr = share of clean cards with a non-empty prediction
```

Per-record `jaccard`, `precision`, `recall` and `f1` are also stored in the C5
reports. Interval estimates use the Wilson score interval at z = 1.96.

## Reproducing the reported aggregates

`score_reports.py` recomputes every published aggregate from the frozen
per-card records and checks it against the stored summary:

```bash
python experiments/score_reports.py --strict
```

This needs no API access and currently reproduces all 17 three-seed reports
(C3: nine; C5: eight).

## Dependencies and data boundaries

- API credentials for the model providers.
- Qwen and OpenAI runs use separate provider adapters (`qwen38_provider.py`,
  `openai_provider.py`).
- GISAID sequence data remain under the GISAID Database Access Agreement; the
  cards carry aggregated statistics only.

## Licence

Code: Apache-2.0 (`../LICENSE`). Cards, reports and documentation: CC BY 4.0
(`../docs/LICENSE-DOCS`).
