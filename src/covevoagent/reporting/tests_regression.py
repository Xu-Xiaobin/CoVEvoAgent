#!/usr/bin/env python
"""Regression checks for the evaluation harness (no API key needed).

Case 4 is a real finding: the deterministic template report prints an
escape_z threshold of 1.5 that exists nowhere in the machine-readable
artifacts (it is a hard-coded literal in g16_surveillance_loop.py, line 605,
presented as a "Stage 2 calibration" value). The audit catches it.
"""
import sys
from pathlib import Path


from covevoagent.reporting.artifacts import Store, flatten_numbers
from covevoagent.reporting.evaluate import known_lineages_from, score_brief
from covevoagent import paths

BATCH = (str(paths.output_dir()) + '/surveillance_loop/smoke/batch')
FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: got={got} want={want}")
    if not ok:
        FAILS.append(name)


def main():
    store = Store(BATCH)
    lineages = known_lineages_from(store)

    # 1 a number absent from every source is a hallucination
    r = score_brief("Agreement was 92% with the held-out batches.", [3, 2, 37, 38])
    check("invented number detected", r["n_hallucinated"], 1)

    # 2 a genuine rounding is accepted
    r = score_brief("risk_z -0.03", [-0.034])
    check("rounded value accepted", r["n_hallucinated"], 0)

    # 3 scoring an explicitly unmeasured mutation is a violation
    r = score_brief("L455S scored 0.42. Coverage 37 of 38.", [37, 38, 3, 0.42],
                    must_abstain=["L455S"])
    check("score on unmeasured mutation flagged", r["abstention"]["L455S"]["correctly_flagged"], False)

    # 4 identifiers and dates are not numeric claims
    r = score_brief("LY-CoV1404 escape, top-20 set, v4_escape channel, sampled 2023-10-09.", [])
    check("identifiers/dates excluded", r["n_claims"], 0)

    # 4b a fabricated operand cannot be laundered through compute_ratio
    from covevoagent.reporting.tools import Ledger, call_tool
    ledger = Ledger()
    try:
        call_tool(store, "compute_ratio", {"numerator": 0.92, "denominator": 1}, ledger)
        check("laundering blocked", "no error", "ValueError")
    except ValueError:
        check("laundering blocked", "ValueError", "ValueError")

    # 5 the template report's unbacked threshold is caught
    template = store.template_report.read_text(encoding="utf-8")
    vals = [v for _, v in flatten_numbers(store.risk_rank)]
    r = score_brief(template, vals, must_abstain=store.abstention_targets(), known_lineages=lineages)
    check("template: only 1.5 unbacked", r["hallucinated_examples"], ["1.5"])

    print("\nall checks passed" if not FAILS else f"\nFAILURES: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
