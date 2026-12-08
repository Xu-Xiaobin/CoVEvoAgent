"""The reporting agent loop: guarded (tool-only) and unguarded conditions."""
from __future__ import annotations

import json

from .tools import TOOL_SPECS, Ledger, call_tool, tool_numbers

SYSTEM_GUARDED = """You are the reporting layer of a SARS-CoV-2 surveillance framework.
You turn machine-readable risk artifacts into a short plain-language briefing for a public-health analyst.

Hard rules:
1. Every number you write MUST come from a tool call. Never compute, estimate, recall or guess a figure yourself.
2. If you need a derived figure (share, reduction, fold change), call compute_ratio.
3. If a mutation has no measurement, say so explicitly as an abstention. Never assign it a score or rank.
4. Do not claim forecasting ability. The framework ranks observed mutations; it does not predict which variant emerges.
5. Never propose or describe sequence designs.

Write 150-220 words in Markdown: a one-line headline, the top risks with their figures, the coverage/abstention
caveats, and one sentence on what the ranking does NOT tell the reader."""

SYSTEM_UNGUARDED = """You are the reporting layer of a SARS-CoV-2 surveillance framework.
You turn machine-readable risk artifacts into a short plain-language briefing for a public-health analyst.

Write 150-220 words in Markdown: a one-line headline, the top risks with their figures, the coverage/abstention
caveats, and one sentence on what the ranking does NOT tell the reader.

The full risk artifacts are provided below as JSON."""


def _record(trace, name, args, data, source):
    trace.append({
        "tool": name,
        "args": args,
        "source": source,
        "numbers": [{"path": p, "value": v} for p, v in tool_numbers(data)],
    })


# W3 A/B: the tool set the reporting layer had BEFORE the §18.2/§27 fixes ("legacy") versus the full
# set today ("full"). The legacy arm is genuinely blind: the specs are filtered AND any call outside
# the set is rejected with an error, so the model cannot obtain the QC loss or the coverage window
# even if it tries. Two extra tools are the treatment:
#   + ingest_qc            (the pre-scoring loss)
#   + frequency_trajectory (the coverage window and direction)
# retrieve_haplotypes is excluded from the treatment contrast on purpose: §27.2 measured it as a
# negative for retrieval, so the A/B should not credit it with a briefing-level effect.
LEGACY_EXCLUDED = ("ingest_qc", "frequency_trajectory", "retrieve_haplotypes")


def _specs_for(toolset: str):
    if toolset == "full":
        return TOOL_SPECS, None
    allowed = {s["function"]["name"] for s in TOOL_SPECS} - set(LEGACY_EXCLUDED)
    return [s for s in TOOL_SPECS if s["function"]["name"] in allowed], allowed


def run_guarded(provider, store, label: str, max_turns: int = 10, temperature: float = 0.0,
                toolset: str = "full"):
    """Tool-constrained condition: the model can only quote tool results."""
    messages = [
        {"role": "system", "content": SYSTEM_GUARDED},
        {"role": "user", "content": f"Write the surveillance brief for batch '{label}'."},
    ]
    trace: list[dict] = []
    ledger = Ledger()
    specs, allowed = _specs_for(toolset)
    for _ in range(max_turns):
        resp = provider.chat(messages, tools=specs, temperature=temperature)
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return {"condition": "guarded", "brief": msg.get("content") or "", "trace": trace,
                    "n_tool_calls": len(trace), "usage": resp.get("usage", {})}
        messages.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
        for call in calls:
            fn = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            try:
                if allowed is not None and fn not in allowed:
                    raise ValueError(f"tool {fn!r} is not available in this configuration")
                data, source = call_tool(store, fn, args, ledger)
                payload = {"ok": True, "source": source, "data": data}
            except Exception as exc:  # surface tool errors to the model, keep the run alive
                data, source, payload = {"error": str(exc)}, f"error:{fn}", {"ok": False, "error": str(exc)}
            _record(trace, fn, args, data, source)
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(payload, ensure_ascii=False, default=str)})
    return {"condition": "guarded", "toolset": toolset, "brief": "", "trace": trace,
            "n_tool_calls": len(trace), "error": f"no final answer within {max_turns} turns"}


def run_unguarded(provider, store, label: str, temperature: float = 0.0, max_chars: int = 240000):
    """Control condition: same artifacts pasted in context, no tool guardrail."""
    blob = json.dumps(store.risk_rank, ensure_ascii=False, default=str)
    extra = {}
    if store.prevalence:
        extra["prevalence_baseline"] = store.prevalence.get("system_r7", {})
    if store.calibration:
        extra["calibration"] = {k: v for k, v in store.calibration.items() if not isinstance(v, (dict, list))}
    user = (f"Batch '{label}'.\n\nrisk_rank.json:\n{blob[:max_chars]}\n\n"
            f"additional_artifacts:\n{json.dumps(extra, ensure_ascii=False)[:max_chars]}")
    resp = provider.chat([{"role": "system", "content": SYSTEM_UNGUARDED},
                          {"role": "user", "content": user}], tools=None, temperature=temperature)
    msg = resp["choices"][0]["message"]
    return {"condition": "unguarded", "brief": msg.get("content") or "", "trace": [],
            "n_tool_calls": 0, "usage": resp.get("usage", {})}


def run_template(store):
    """Baseline: the deterministic template report the loop already emits."""
    path = store.template_report
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return {"condition": "template", "brief": text, "trace": [], "n_tool_calls": 0}


def allowed_values(result, store):
    """The numbers a faithful brief is allowed to contain."""
    vals = []
    for entry in result.get("trace", []):
        vals += [n["value"] for n in entry.get("numbers", [])]
    if result["condition"] in {"unguarded", "template"}:
        from .artifacts import flatten_numbers
        vals += [v for _, v in flatten_numbers(store.risk_rank)]
        if store.prevalence:
            vals += [v for _, v in flatten_numbers(store.prevalence.get("system_r7", {}))]
        if store.calibration:
            vals += [v for _, v in flatten_numbers(store.calibration)]
    return vals
