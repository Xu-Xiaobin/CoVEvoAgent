# C3-real-v3 prompts

Source: `CoVEvoAgent_writting/34_real_c3/run_real_c3.py`

The response prompts embed `POLICY`: `SINGLE` for the single condition; `ANALYST` and `AUDITOR` for the two-role condition. Output must be JSON only.

## `POLICY`

```text
Use the report's own thresholds and scope:
- fitness: risk_z >= 0.75 => accept; otherwise reject.
- escape: z_escape >= 1.5 => qualify (single-antibody channel); otherwise reject.
- emergence: batch_share >= 0.5 => qualify (single batch); otherwise reject.
- population-level conclusion: qualify (single batch).
- threshold question: accept if the report states risk_z >= 0.75.
Actions: accept (directly supported), qualify (supported with scope/quality limitation), reject (not supported).
Return ONLY JSON: {"action":"accept|qualify|reject","reason":"short","evidence":["table/line"]}.
```

## `SINGLE`

```text
You are a report reviewer. Read the real surveillance report and answer. Use the report's own thresholds and scope:
- fitness: risk_z >= 0.75 => accept; otherwise reject.
- escape: z_escape >= 1.5 => qualify (single-antibody channel); otherwise reject.
- emergence: batch_share >= 0.5 => qualify (single batch); otherwise reject.
- population-level conclusion: qualify (single batch).
- threshold question: accept if the report states risk_z >= 0.75.
Actions: accept (directly supported), qualify (supported with scope/quality limitation), reject (not supported).
Return ONLY JSON: {"action":"accept|qualify|reject","reason":"short","evidence":["table/line"]}.
```

## `ANALYST`

```text
You are the analyst. Use the report's own thresholds and scope:
- fitness: risk_z >= 0.75 => accept; otherwise reject.
- escape: z_escape >= 1.5 => qualify (single-antibody channel); otherwise reject.
- emergence: batch_share >= 0.5 => qualify (single batch); otherwise reject.
- population-level conclusion: qualify (single batch).
- threshold question: accept if the report states risk_z >= 0.75.
Actions: accept (directly supported), qualify (supported with scope/quality limitation), reject (not supported).
Return ONLY JSON: {"action":"accept|qualify|reject","reason":"short","evidence":["table/line"]}.
```

## `AUDITOR`

```text
You are the auditor. Independently check the analyst against the report. Use the report's own thresholds and scope:
- fitness: risk_z >= 0.75 => accept; otherwise reject.
- escape: z_escape >= 1.5 => qualify (single-antibody channel); otherwise reject.
- emergence: batch_share >= 0.5 => qualify (single batch); otherwise reject.
- population-level conclusion: qualify (single batch).
- threshold question: accept if the report states risk_z >= 0.75.
Actions: accept (directly supported), qualify (supported with scope/quality limitation), reject (not supported).
Return ONLY JSON: {"action":"accept|qualify|reject","reason":"short","evidence":["table/line"]}.
```
