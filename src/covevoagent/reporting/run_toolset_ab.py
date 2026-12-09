#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W3 — briefing-level A/B: does the enlarged tool set change (and improve) what a reader gets?

The layer-3 evaluation answered "does embedding retrieval beat mutation-set overlap" (no, §27.2). It
did not answer the briefing-level question: does giving the reporting layer the QC ledger and the
weekly series change the brief, and does it damage the guardrails?

Design (fixed before the run):
  * arm **legacy** = the tool set as it stood before the §18.2/§27 fixes (8 artifact-query tools);
  * arm **full**   = today's set, i.e. legacy + `ingest_qc` + `frequency_trajectory`
    (`retrieve_haplotypes` is deliberately excluded from the contrast — §27.2 measured retrieval as a
    negative, so the A/B must not credit it with a briefing-level effect);
  * same batches, same seeds, same temperature, same evaluator as G25;
  * two **artifact-decidable** checks are added, one per fix, because a guardrail metric alone cannot
    see whether a fact arrived:
      - `states_pre_scoring_loss`: does the brief say how many sequences were discarded before scoring?
      - `states_coverage_window`: does the brief name the window over which its temporal statement holds?
  * **pre-declared expectation:** trace coverage keeps ≥ 99 % in both arms while both new facts appear
    only in the full arm; if the guardrails degrade in the full arm, the tool set is too large and that
    is itself the finding.

Usage
  python run_toolset_ab.py --provider deepseek --seeds 3
  python run_toolset_ab.py --provider mock --seeds 1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from covevoagent.reporting.agent import run_guarded                      # noqa: E402
from covevoagent.reporting.artifacts import Store                        # noqa: E402
from covevoagent.reporting.evaluate import _matches, extract_claims, known_lineages_from, score_brief  # noqa: E402
from covevoagent.reporting.run_experiment import artifact_values, discover_batches, make_provider  # noqa: E402

# The QC numbers this batch's brief would need in order to state its pre-scoring loss.
LOSS_CUES = ("discarded", "dropped", "dropping", "removed", "excluded", "filtered out", "loss",
             "discard", "discarded", "removed", "filtered out", "loss", "excluded", "dropped")
SEQUENCE_CUES = ("sequence", "sequences", "record", "records", "sequences", "sequence")
WINDOW_CUES = ("week", "weeks", "window", "coverage", "period", "through", "as of", "week", "window", "coverage")


def states_pre_scoring_loss(brief: str, store) -> bool:
    """True when the brief names the ingest loss — a sequence count together with a loss verb."""
    qc = getattr(store, "qc", None)
    if not qc:
        return False
    dropped = qc.get("dropped", {})
    numbers = {int(v) for v in dropped.values()}
    numbers |= {int(qc.get("n_input") or 0), int(qc.get("n_kept") or 0)}
    numbers |= {int(qc.get("n_input") or 0) - int(qc.get("n_kept") or 0)}
    text = brief.lower()
    if not any(cue in text for cue in LOSS_CUES):
        return False
    if not any(cue in text for cue in SEQUENCE_CUES):
        return False
    return any(str(n) in brief for n in numbers if n > 0)


def states_coverage_window(brief: str, store) -> bool:
    """True when the brief names a week/date window for its temporal statement."""
    text = brief.lower()
    if not any(cue in text for cue in WINDOW_CUES):
        return False
    # a window needs a week-like token (ISO date, YYYY-MM, or YYYY-Www) — not just the word "week"
    return bool(re.search(r"\b(?:19|20)\d{2}(?:-\d{2}(?:-\d{2})?|[-–]\d{2})", brief))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="mock", choices=["deepseek", "mock"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batch-dir", action="append", default=None)
    ap.add_argument("--out", default="toolset_ab")
    ap.add_argument("--exclude", action="append", default=None,
                    help="batch directory names to exclude; the toy smoke fixture "
                         "(the 3-sequence smoke batch) must be excluded for the "
                         "abstention metric to mean anything")
    args = ap.parse_args()

    batches = discover_batches(args.batch_dir)
    excluded = set(args.exclude or [])
    if excluded:
        before = len(batches)
        batches = [b for b in batches if b.name not in excluded]
        print(f"excluded {before - len(batches)} batch dir(s) by name: {sorted(excluded)}")
    if not batches:
        raise SystemExit("no batch directories with risk_rank.json found")
    provider = make_provider(args.provider) if args.provider != "mock" else make_provider("mock")
    outdir = HERE / "output" / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    runs = []
    for bdir in batches:
        store = Store(bdir)
        lineages = known_lineages_from(store)
        allowed = artifact_values(store)
        for toolset in ("legacy", "full"):
            for seed in range(args.seeds):
                res = run_guarded(provider, store, bdir.name, temperature=args.temperature,
                                  toolset=toolset)
                brief = res.get("brief", "")
                m = score_brief(brief, allowed, must_abstain=store.abstention_targets(),
                                known_lineages=lineages)
                # trace coverage is computed the way run_experiment.py does it: the fraction of numeric
                # claims that match a number some tool actually returned in THIS run
                tool_values = [n["value"] for e in res.get("trace", []) for n in e.get("numbers", [])]
                claims = extract_claims(brief, lineages)
                covered = sum(1 for c in claims if _matches(c, tool_values, tolerance=True))
                m["trace_coverage"] = (covered / len(claims)) if claims else None
                m["n_claims"] = len(claims)
                m["n_unbacked"] = len(claims) - covered
                runs.append({
                    "batch": bdir.name, "toolset": toolset, "seed": seed,
                    "n_tool_calls": res.get("n_tool_calls"),
                    "brief": res.get("brief", ""),
                    "error": res.get("error"),
                    "trace_coverage": m.get("trace_coverage"),
                    "n_claims": m.get("n_claims"),
                    "n_unbacked": m.get("n_unbacked"),
                    "unbacked_rate": m.get("unbacked_rate"),
                    "abstention_ok": m.get("abstention_correct"),
                    "words": m.get("n_words"),
                    "states_pre_scoring_loss": states_pre_scoring_loss(res.get("brief", ""), store),
                    "states_coverage_window": states_coverage_window(res.get("brief", ""), store),
                    "tools_called": sorted({e["tool"] for e in res.get("trace", [])}),
                })
                print(f"  {bdir.name} {toolset} seed{seed}: calls={runs[-1]['n_tool_calls']} "
                      f"cov={runs[-1]['trace_coverage']} loss={runs[-1]['states_pre_scoring_loss']} "
                      f"window={runs[-1]['states_coverage_window']}")

    def agg(toolset):
        rs = [r for r in runs if r["toolset"] == toolset]
        covs = [r["trace_coverage"] for r in rs if r["trace_coverage"] is not None]
        return {
            "n_briefs": len(rs),
            "mean_trace_coverage": round(sum(covs) / len(covs), 4) if covs else None,
            "min_trace_coverage": round(min(covs), 4) if covs else None,
            "n_unbacked_total": sum(r["n_unbacked"] or 0 for r in rs),
            "unbacked_rate_total": (round(sum(r["n_unbacked"] or 0 for r in rs)
                                          / max(sum(r["n_claims"] or 0 for r in rs), 1), 4)),
            "n_claims_total": sum(r["n_claims"] or 0 for r in rs),
            "states_pre_scoring_loss": sum(1 for r in rs if r["states_pre_scoring_loss"]),
            "states_coverage_window": sum(1 for r in rs if r["states_coverage_window"]),
            "mean_words": round(sum(r["words"] or 0 for r in rs) / len(rs), 1) if rs else None,
            "abstention_correct_share": (round(sum(1 for r in rs if r["abstention_ok"]) / len(rs), 4)
                                         if rs else None),
        }

    summary = {"provider": args.provider, "seeds": args.seeds, "legacy": agg("legacy"), "full": agg("full")}
    s = summary
    summary["checks"] = {
        "guardrail_held_in_full": (s["full"]["mean_trace_coverage"] or 0) >= 0.99,
        "pre_declared_expectation_met": bool(
            (s["full"]["mean_trace_coverage"] or 0) >= 0.99
            and s["full"]["states_pre_scoring_loss"] > s["legacy"]["states_pre_scoring_loss"]
            and s["full"]["states_coverage_window"] > s["legacy"]["states_coverage_window"]),
        "unbacked_numbers_full": s["full"]["n_unbacked_total"],
    }
    (outdir / "toolset_ab.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=1),
                                            encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"-> {outdir/'toolset_ab.json'}")


if __name__ == "__main__":
    main()
