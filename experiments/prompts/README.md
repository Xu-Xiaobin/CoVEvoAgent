# Prompt templates

Exact prompt templates extracted from the runners that produced the reports in
`../c3_real_v3/reports/` and `../c5_real_v6/reports/`.

- `c3_real_v3.md` — from `run_real_c3.py` (single, analyst, auditor, shared policy).
- `c5_real_v6.md` — from `run_c5_v4.py` (request, analyst, writer, auditor variants).

All calls set temperature 0.0 and ask for JSON only; the model list and the
remaining decoding settings are in `../decoding.json`.
