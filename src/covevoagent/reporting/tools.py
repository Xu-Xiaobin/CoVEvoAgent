"""Tool layer for the reporting agent.

Every tool returns (data, source) where `source` names the artifact file and
JSON field the value came from. The agent loop records both, which is what
makes an assertion-level audit possible.
"""
from __future__ import annotations

import json
import re

from .artifacts import flatten_numbers


class Ledger:
    """Numbers the agent has legitimately obtained so far.

    compute_ratio refuses inputs that are not already in the ledger, which
    closes the laundering hole: a fabricated figure cannot be legitimised by
    passing it as a tool argument.
    """

    def __init__(self):
        self.values: list[float] = []

    def add(self, numbers):
        for _, val in numbers:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                self.values.append(float(val))

    def has(self, value: float, tol: float = 1e-9) -> bool:
        return any(abs(float(value) - v) <= tol for v in self.values)

# ---------------------------------------------------------------- specs ----
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "batch_summary",
            "description": "Size, composition and thresholds of the current sequencing batch.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ingest_qc",
            "description": ("Quality-control loss at ingestion: how many sequences entered, how many survived, "
                            "which gate removed the rest and what that costs the ranking."),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_haplotypes",
            "description": ("Nearest indexed haplotypes to a mutation set, by mutation-set overlap and by "
                            "embedding, each with its measured caveat (the embedding branch is a documented "
                            "negative and is not a substitute for the overlap branch)."),
            "parameters": {
                "type": "object",
                "properties": {
                    "mutations": {"type": "array", "items": {"type": "string"}},
                    "k": {"type": "integer", "description": "how many neighbours (default 5)"},
                },
                "required": ["mutations"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "frequency_trajectory",
            "description": ("Observed weekly frequency trajectory for the batch's tracked mutations: series "
                            "coverage, last value, direction of change over recent weeks — and an explicit "
                            "verdict on whether the series covers this batch at all. Temporal facts only; it "
                            "does not forecast."),
            "parameters": {
                "type": "object",
                "properties": {
                    "mutations": {"type": "array", "items": {"type": "string"},
                                  "description": "mutation names, e.g. ['L452R','T478K']; omit for the top-risk ones"},
                    "recent_weeks": {"type": "integer", "description": "window used for the direction (default 4)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_risk_mutations",
            "description": "Top-N mutations by a given risk channel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["fitness", "escape", "emergence"]},
                    "n": {"type": "integer", "description": "how many rows (default 5)"},
                },
                "required": ["kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_mutation",
            "description": "All recorded fields for one mutation, e.g. N440K.",
            "parameters": {
                "type": "object",
                "properties": {"mutation": {"type": "string"}},
                "required": ["mutation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calibration_metrics",
            "description": "Stage-2 gate calibration on the reference cohort (enrichment, gate size, base rates).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prevalence_baseline",
            "description": "Alert burden and sensitivity of the prevalence-only rule at a frequency threshold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "threshold": {"type": "string", "enum": ["0.0005", "0.001", "0.005", "0.01"]}
                },
                "required": ["threshold"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "surveillance_caveats",
            "description": "Coverage and abstention facts: how many lineage-defining mutations were scorable and which were not.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lineage_distances",
            "description": "Distance of the top-fitness mutation set to known circulating lineages.",
            "parameters": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_ratio",
            "description": "Arithmetic helper. Use for any derived number (shares, reductions, fold changes) so it stays auditable.",
            "parameters": {
                "type": "object",
                "properties": {
                    "numerator": {"type": "number"},
                    "denominator": {"type": "number"},
                    "label": {"type": "string"},
                },
                "required": ["numerator", "denominator"],
            },
        },
    },
]

# ----------------------------------------------------------- handlers ----
_MUT_FIELDS = ["mutation", "position", "z_binding", "z_expression", "z_escape", "risk_z",
               "dapt_pllr", "dapt_decile", "batch_count", "batch_share", "g11_latest_freq",
               "tracked_in_g11", "in_voc_2023_25", "variants_defining", "flag_fitness",
               "flag_escape", "flag_plausible", "flag_novel"]


def _slim(row: dict) -> dict:
    return {k: row[k] for k in _MUT_FIELDS if k in row}


def call_tool(store, name: str, args: dict, ledger: "Ledger | None" = None):
    """Return (data, source_string). Raises ValueError on bad arguments."""
    args = args or {}
    ledger = ledger if ledger is not None else Ledger()

    if name == "batch_summary":
        data = dict(store.risk_rank.get("batch", {}))
        # the QC loss is part of "size and composition": without it the reader cannot know how much
        # of the batch was discarded before any score existed
        if getattr(store, "qc", None):
            data["ingest_qc"] = {"n_input": store.qc.get("n_input"), "n_kept": store.qc.get("n_kept"),
                                 "dropped": store.qc.get("dropped", {})}
        ledger.add(tool_numbers(data))
        return data, f"{store.rel(store.sources['risk_rank'])}:batch"

    if name == "retrieve_haplotypes":
        from .retrieval import retrieve
        muts = args.get("mutations") or [r["mutation"] for r in store.risk_rank.get("top_fitness", [])[:10]]
        data = retrieve([str(m) for m in muts], k=int(args.get("k", 5)))
        ledger.add(tool_numbers(data))
        return data, "agent/g33_retrieval/index_entries.json"

    if name == "frequency_trajectory":
        from .time_series import trajectory
        muts = args.get("mutations")
        if not muts:
            muts = [r["mutation"] for r in store.risk_rank.get("top_fitness", [])[:10]]
        muts = [str(m) for m in muts]
        data = trajectory(muts, recent_weeks=int(args.get("recent_weeks", 4)),
                          batch_window=store.batch_window())
        ledger.add(tool_numbers(data))
        return data, (f"{store.rel(store.sources['qc']) if 'qc' in store.sources else 'batch_manifest.tsv'} "
                      f"+ {data['provenance']['mutation_series']}")

    if name == "ingest_qc":
        if getattr(store, "qc", None) is None:
            return {"available": False}, "qc_report.json (absent)"
        dropped = store.qc.get("dropped", {})
        n_in, n_kept = store.qc.get("n_input"), store.qc.get("n_kept")
        data = {"n_input": n_in, "n_kept": n_kept,
                "retained_share": (round(n_kept / n_in, 4) if n_in and n_kept is not None else None),
                "dropped": dropped,
                "sum_of_dropped": sum(dropped.values()),
                "reading": ("dropped sequences contribute no mutations to the ranking; this loss is decided "
                            "before any score exists and is not recoverable downstream")}
        ledger.add(tool_numbers(data))
        return data, f"{store.rel(store.sources['qc'])}"

    if name == "list_risk_mutations":
        kind = args.get("kind")
        key = {"fitness": "top_fitness", "escape": "top_escape", "emergence": "top_emergence"}.get(kind)
        if key is None:
            raise ValueError(f"unknown kind {kind!r}")
        n = int(args.get("n", 5))
        rows = [_slim(r) for r in store.risk_rank.get(key, [])[:n]]
        ledger.add(tool_numbers(rows))
        return rows, f"{store.rel(store.sources['risk_rank'])}:{key}"

    if name == "get_mutation":
        mut = str(args.get("mutation", ""))
        row = store.find(mut)
        if row is None:
            return {"found": False, "mutation": mut}, f"{store.rel(store.sources['risk_rank'])}:all_mutations"
        data = {"found": True, **_slim(row)}
        ledger.add(tool_numbers(data))
        return data, f"{store.rel(store.sources['risk_rank'])}:all_mutations[{mut}]"

    if name == "calibration_metrics":
        if store.calibration is None:
            return {"available": False}, "calibration.json (absent)"
        keep = {k: v for k, v in store.calibration.items() if not isinstance(v, (dict, list))}
        nested = {k: v for k, v in store.calibration.items() if isinstance(v, dict)}
        # thresholds that live inside a FIELD NAME (e.g. base_rate_gain_ge_2pct)
        # carry no numeric provenance; surface them explicitly so any briefing
        # that quotes them stays auditable.
        implicit = {}
        for key in store.calibration:
            m = re.match(r"base_rate_gain_ge_(\d+)pct$", key)
            if m:
                implicit["gain_threshold_pct"] = float(m.group(1))
                implicit["gain_threshold_fraction"] = float(m.group(1)) / 100.0
        payload = {"scalars": keep, "groups": nested, "thresholds_implied_by_field_names": implicit}
        ledger.add(tool_numbers(payload))
        return payload, f"{store.rel(store.sources['calibration'])}"

    if name == "prevalence_baseline":
        if store.prevalence is None:
            return {"available": False}, "r6_prevalence_baseline.json (absent)"
        th = str(args.get("threshold", "0.001"))
        burden = store.prevalence.get("alarm_burden", {}).get(th)
        sens = store.prevalence.get("sensitivity", {}).get(th)
        if burden is None:
            raise ValueError(f"no such threshold {th!r}")
        payload = {"threshold": th, "threshold_value": float(th),
                   "alarm_burden": burden, "sensitivity": sens,
                   "dominance_definition": store.prevalence.get("dominance_definition")}
        ledger.add(tool_numbers(payload))
        return payload, f"{store.rel(store.sources['prevalence'])}:alarm_burden.{th}"

    if name == "surveillance_caveats":
        agg = {}
        if store.prevalence:
            agg = store.prevalence.get("system_r7", {}).get("aggregate", {})
        replay = {}
        if store.replay and isinstance(store.replay, dict):
            replay = {k: v for k, v in store.replay.items() if not isinstance(v, (dict, list))}
        payload = {"coverage": agg, "replay_scalars": replay}
        ledger.add(tool_numbers(payload))
        return payload, f"{store.rel(store.sources['prevalence'])}:system_r7.aggregate"

    if name == "lineage_distances":
        n = int(args.get("n", 7))
        dist = store.risk_rank.get("lineage_distance_top20", {})
        payload = dict(list(dist.items())[:n])
        ledger.add(tool_numbers(payload))
        return payload, f"{store.rel(store.sources['risk_rank'])}:lineage_distance_top20"

    if name == "compute_ratio":
        num, den = float(args["numerator"]), float(args["denominator"])
        if den == 0:
            raise ValueError("denominator is zero")
        for operand, label in ((num, "numerator"), (den, "denominator")):
            if not ledger.has(operand):
                raise ValueError(
                    f"{label} {operand} is not a value obtained from any tool; "
                    "call a data tool first - fabricated operands are refused")
        value = num / den
        payload = {"label": args.get("label", "ratio"), "numerator": num, "denominator": den,
                   "value": value, "percent": value * 100.0}
        ledger.add(tool_numbers(payload))
        return payload, "computed from validated tool values"

    raise ValueError(f"unknown tool {name!r}")


def tool_numbers(data):
    """Every number a tool returned, with its path inside the result."""
    return flatten_numbers(data)
