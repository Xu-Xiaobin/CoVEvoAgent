#!/usr/bin/env python
"""Run the reporting-agent experiment: conditions x batches x seeds.

Conditions
  template   the deterministic template report the loop already emits (no LLM)
  unguarded  LLM writes the brief from the artifacts pasted in context (control)
  guarded    LLM can only quote tool results, every figure carries provenance

Metrics per brief: numeric-claim faithfulness (hallucination rate), trace
coverage, abstention correctness, length. Output is a JSON record plus a
Markdown table that can go straight into the manuscript.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from covevoagent.reporting.agent import allowed_values, run_guarded, run_template, run_unguarded
from covevoagent.reporting.artifacts import REPO, SURV, Store, flatten_numbers
from covevoagent.reporting.evaluate import _matches, blind_review_sheet, extract_claims, known_lineages_from, score_brief

OUT_ROOT = Path(__file__).resolve().parent / "output"


def discover_batches(explicit=None):
    if explicit:
        return [Path(p) for p in explicit]
    found = []
    if SURV.exists():
        for rr in sorted(SURV.rglob("risk_rank.json")):
            found.append(rr.parent)
    return found


def make_provider(kind: str):
    if kind == "mock":
        from covevoagent.reporting.llm import MockProvider
        return MockProvider()
    from covevoagent.reporting.llm import DeepSeekProvider
    return DeepSeekProvider()


def artifact_values(store) -> list:
    vals = [v for _, v in flatten_numbers(store.risk_rank)]
    if store.prevalence:
        vals += [v for _, v in flatten_numbers(store.prevalence.get("system_r7", {}))]
    if store.calibration:
        vals += [v for _, v in flatten_numbers(store.calibration)]
    return vals


def evaluate(result, store):
    lineages = known_lineages_from(store)
    tool_values = [n["value"] for entry in result.get("trace", []) for n in entry.get("numbers", [])]
    allowed = tool_values if result["condition"] == "guarded" else artifact_values(store)
    if result["condition"] == "template":
        allowed = artifact_values(store)

    metrics = score_brief(result["brief"], allowed, must_abstain=store.abstention_targets(),
                          known_lineages=lineages)

    claims = extract_claims(result["brief"], lineages)
    if result["condition"] == "guarded":
        covered = sum(1 for c in claims if _matches(c, tool_values, tolerance=True))
        metrics["trace_coverage"] = (covered / len(claims)) if claims else None
        metrics["n_trace_unsupported"] = len(claims) - covered
    else:
        metrics["trace_coverage"] = None
        metrics["n_trace_unsupported"] = None
    metrics.update({"condition": result["condition"], "n_tool_calls": result.get("n_tool_calls", 0),
                    "usage": result.get("usage", {})})
    return metrics


def markdown_table(records) -> str:
    head = ("| condition | briefs | numeric claims | hallucination rate | trace coverage "
            "| abstention correct | words |\n|---|---:|---:|---:|---:|---:|---:|\n")
    rows = []
    by_cond = {}
    for rec in records:
        by_cond.setdefault(rec["metrics"]["condition"], []).append(rec["metrics"])
    for cond in ("template", "unguarded", "guarded"):
        if cond not in by_cond:
            continue
        ms = by_cond[cond]
        claims = sum(m["n_claims"] for m in ms)
        halluc = sum(m["n_hallucinated"] for m in ms)
        cov = [m["trace_coverage"] for m in ms if m["trace_coverage"] is not None]
        abst = [m["abstention_correct"] for m in ms if m["abstention_correct"] is not None]
        words = sum(m["n_words"] for m in ms) / len(ms) if ms else 0
        rows.append("| {} | {} | {} | {} | {} | {} | {:.0f} |".format(
            cond, len(ms), claims,
            f"{halluc / claims:.3f}" if claims else "n/a",
            f"{sum(cov) / len(cov):.3f}" if cov else "n/a (no tool trace)",
            f"{sum(abst) / len(abst):.3f}" if abst else "n/a",
            words))
    return head + "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="mock", choices=["mock", "deepseek"])
    ap.add_argument("--conditions", default="template,unguarded,guarded")
    ap.add_argument("--batch-dir", action="append", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    batches = discover_batches(args.batch_dir)
    if not batches:
        raise SystemExit("no batches found (no risk_rank.json under the surveillance output dir)")
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    run_id = args.out or f"{args.provider}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = OUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records, briefs = [], {}
    for batch_dir in batches:
        store = Store(batch_dir)
        label = batch_dir.name
        for cond in conditions:
            for seed in range(args.seeds):
                if cond == "template":
                    result = run_template(store)
                    if seed > 0:
                        continue
                else:
                    provider = make_provider(args.provider)
                    result = (run_guarded(provider, store, label, temperature=args.temperature)
                              if cond == "guarded"
                              else run_unguarded(provider, store, label, temperature=args.temperature))
                metrics = evaluate(result, store)
                key = f"{label}::{cond}::s{seed}"
                records.append({"batch": label, "seed": seed, "key": key,
                                "brief": result["brief"], "metrics": metrics,
                                "trace": result.get("trace", [])})
                briefs[key] = result
                print(f"  {key}: claims={metrics['n_claims']} halluc={metrics['n_hallucinated']} "
                      f"cov={metrics['trace_coverage']} abst={metrics['abstention_correct']}")

    summary = markdown_table(records)
    (out_dir / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    if any(r["metrics"]["condition"] != "template" for r in records):
        blind_review_sheet({k: {"condition": v["condition"], "brief": v["brief"]} for k, v in briefs.items()},
                           out_dir)
    print("\n" + summary)
    print(f"written -> {out_dir.relative_to(REPO)}")


if __name__ == "__main__":
    main()
