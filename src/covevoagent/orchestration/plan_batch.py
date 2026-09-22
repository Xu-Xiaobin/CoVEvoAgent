#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G32 planner arm — the two-arm comparison the audit half deferred.

Arm D (deterministic): the registry defaults, i.e. the deployed loop.
Arm P (planner): an LLM chooses an action per gate, from the registry's alternatives only, with a
reason, given the *evidence* the audit half already measured.

What is compared, fixed in advance:
  * **validation** — every planned action must be one of the registry's declared alternatives; an
    undeclared action is rejected, not repaired (a planner that can invent actions is not auditable);
  * **deviation** — how many gates the planner moves off the deterministic default, and which;
  * **counterfactual** — for a deviation to mean anything it must change an outcome, so a deviation on
    `high_ambiguity` is scored by the audit half's own measured pair (recoverable, recoverable-and-valid)
    and a deviation elsewhere is recorded as `no_measured_effect` rather than credited;
  * **reproducibility** — a plan that keeps the defaults must reproduce the deployed path exactly, which
    the ledger already verifies against `qc_report.json` (so the check is inherited, not re-asserted).

Usage
  python plan_batch.py --provider deepseek --seeds 3        # live
  python plan_batch.py --provider mock --seeds 1            # offline shape test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
from .decision_spec import GATES  # noqa: E402

LEDGER = HERE / "decision_ledger.json"

SYSTEM = """You are the orchestration layer of a SARS-CoV-2 genomic surveillance framework.
A batch of sequences has arrived. The deterministic pipeline applies a fixed gate at each decision point;
your job is to choose, for each gate, the action the pipeline should take for THIS batch, and to justify it.

Hard rules:
1. For each gate you may only choose one of the actions listed in "alternatives". Do not invent actions.
2. Justify each choice from the supplied evidence. If the evidence does not support a deviation, keep the default.
3. A deviation is expensive: it must be expected to change a measured outcome. Recovery is only counted
   when the record passes the validity bound (canonical length, resolved residues consistent with reference).
4. This is a surveillance tool. Never propose or describe sequence designs.

Answer with a single JSON object, no prose outside it:
{"decisions": [{"gate": "...", "action": "...", "reason": "<= 200 chars", "expected_effect": "<= 120 chars"}],
 "overall": "<= 200 chars"}
Include every gate exactly once."""

MOCK_PLAN = {"decisions": [
    {"gate": g["gate"], "action": g["default_action"],
     "reason": "mock provider: registry default", "expected_effect": "none"} for g in GATES],
    "overall": "mock plan reproducing the deterministic path"}


def evidence_for(batch: dict) -> dict:
    """The evidence a planner gets: measured gate statistics, never the raw corpus."""
    out = {"batch": batch["batch"], "cross_check": batch["cross_check"], "gates": {}}
    for row in batch["rows"]:
        out["gates"][row["gate"]] = {
            "observed": row["observed"],
            "threshold": row["threshold"],
            "default_action": row["action"],
            "alternatives": row["alternatives"],
            "consequence_of_default": row["consequence"],
            "evidence_fields": row["evidence_fields"],
            "measured": row["evidence_stats"],
            "examples": row["examples"],
        }
    return out


def validate(plan: dict) -> tuple[dict, list[str]]:
    """Every action must be a declared alternative; undeclared actions are rejected, not repaired."""
    by_gate = {g["gate"]: g for g in GATES}
    problems: list[str] = []
    decisions = {}
    seen = set()
    for d in plan.get("decisions", []):
        gate, action = d.get("gate"), d.get("action")
        if gate not in by_gate:
            problems.append(f"unknown gate {gate!r}")
            continue
        if gate in seen:
            problems.append(f"duplicate gate {gate!r}")
            continue
        seen.add(gate)
        if action not in by_gate[gate]["alternatives"]:
            problems.append(f"{gate}: action {action!r} not in alternatives {by_gate[gate]['alternatives']}")
            continue
        decisions[gate] = {"action": action, "reason": (d.get("reason") or "")[:300],
                           "expected_effect": (d.get("expected_effect") or "")[:200]}
    missing = [g for g in by_gate if g not in seen]
    if missing:
        problems.append(f"missing gates: {missing}")
    return decisions, problems


def score_deviation(batch: dict, decisions: dict) -> dict:
    rows = {r["gate"]: r for r in batch["rows"]}
    deviations, credits = [], []
    for gate, d in decisions.items():
        default = next(g["default_action"] for g in GATES if g["gate"] == gate)
        if d["action"] == default:
            continue
        row = rows.get(gate, {})
        rec = {"gate": gate, "from": default, "to": d["action"], "reason": d["reason"]}
        if gate == "high_ambiguity" and d["action"] == "recover_if_valid":
            stats = row.get("evidence_stats") or {}
            rec["measured_pair"] = {"recoverable": row.get("recoverable_under_planner"),
                                    "recoverable_and_valid": row.get("recoverable_and_valid")}
            rec["effect"] = ("changes the ranking" if (row.get("recoverable_and_valid") or 0) > 0
                             else "no_measured_effect (zero recoverable-and-valid records)")
            if (row.get("recoverable_and_valid") or 0) > 0:
                credits.append(gate)
        else:
            rec["effect"] = "no_measured_effect (no scored counterfactual for this gate)"
        deviations.append(rec)
    return {"n_deviations": len(deviations), "deviations": deviations,
            "gates_with_measured_effect": credits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="mock", choices=["deepseek", "mock"])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="planner_arm")
    args = ap.parse_args()

    ledger = json.loads(LEDGER.read_text())
    if args.provider == "deepseek":
        from covevoagent.reporting.llm import DeepSeekProvider
        provider = DeepSeekProvider()
    else:
        provider = None

    outdir = HERE / "output" / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, batch in ledger["batches"].items():
        ev = evidence_for(batch)
        for seed in range(args.seeds):
            if provider is None:
                raw_plan, usage = MOCK_PLAN, {}
            else:
                resp = provider.chat([
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Batch evidence:\n" + json.dumps(ev, indent=1)},
                ], temperature=0.0 if args.seeds == 1 else 0.7)
                content = resp["choices"][0]["message"].get("content") or ""
                try:
                    start = content.index("{"); end = content.rindex("}") + 1
                    raw_plan = json.loads(content[start:end])
                except (ValueError, json.JSONDecodeError):
                    raw_plan, usage = {"decisions": []}, resp.get("usage", {})
                    results.append({"batch": name, "seed": seed, "parse_error": content[:300],
                                    "decisions": {}, "problems": ["unparseable plan"],
                                    "deviation": {"n_deviations": 0, "deviations": []}})
                    continue
                usage = resp.get("usage", {})
            decisions, problems = validate(raw_plan)
            dev = score_deviation(batch, decisions)
            keeps_defaults = all(
                decisions.get(g["gate"], {}).get("action", g["default_action"]) == g["default_action"]
                for g in GATES)
            results.append({"batch": name, "seed": seed, "overall": raw_plan.get("overall", ""),
                            "decisions": decisions, "problems": problems, "deviation": dev,
                            "keeps_all_defaults": keeps_defaults,
                            "reproduces_deterministic_path": keeps_defaults and not problems,
                            "usage": usage})
    summary = {
        "provider": args.provider, "seeds": args.seeds, "n_runs": len(results),
        "n_valid_plans": sum(1 for r in results if not r["problems"]),
        "n_reproducing_deterministic": sum(1 for r in results if r.get("reproduces_deterministic_path")),
        "n_runs_with_deviation": sum(1 for r in results if r["deviation"]["n_deviations"] > 0),
        "n_runs_with_measured_effect": sum(1 for r in results
                                           if r["deviation"]["gates_with_measured_effect"]),
        "gate_actions": {},
    }
    for g in GATES:
        acts = {}
        for r in results:
            a = r["decisions"].get(g["gate"], {}).get("action")
            if a:
                acts[a] = acts.get(a, 0) + 1
        summary["gate_actions"][g["gate"]] = acts
    (outdir / "planner_arm.json").write_text(json.dumps({"summary": summary, "runs": results}, indent=1),
                                             encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"-> {outdir/'planner_arm.json'}")


if __name__ == "__main__":
    main()
