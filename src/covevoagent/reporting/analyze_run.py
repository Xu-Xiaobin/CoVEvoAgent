#!/usr/bin/env python
"""Detailed breakdown of the real_v1 run: rates with Wilson CIs, examples."""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

def main():
    RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "output/real_v1")
    recs = json.load(open(RUN / "results.json"))


    def wilson(k, n, z=1.96):
        if n == 0:
            return (None, None)
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return (max(0.0, c - h), min(1.0, c + h))


    by = defaultdict(list)
    for r in recs:
        by[r["metrics"]["condition"]].append(r)

    print(f"{'condition':10} {'briefs':>6} {'claims':>7} {'halluc':>7} {'rate':>7} {'95% CI':>16} {'trace cov':>10} {'abstain':>8}")
    for cond in ("template", "unguarded", "guarded"):
        rows = by.get(cond, [])
        claims = sum(r["metrics"]["n_claims"] for r in rows)
        hall = sum(r["metrics"]["n_hallucinated"] for r in rows)
        lo, hi = wilson(hall, claims)
        covs = [r["metrics"]["trace_coverage"] for r in rows if r["metrics"]["trace_coverage"] is not None]
        abst = [r["metrics"]["abstention_correct"] for r in rows if r["metrics"]["abstention_correct"] is not None]
        print(f"{cond:10} {len(rows):>6} {claims:>7} {hall:>7} {hall/claims if claims else 0:>7.3f} "
              f"{f'[{lo:.3f}, {hi:.3f}]':>16} {(sum(covs)/len(covs) if covs else float('nan')):>10.3f} "
              f"{(sum(abst)/len(abst) if abst else float('nan')):>8.3f}")

    print("\n--- hallucination examples (by condition) ---")
    for cond in ("template", "unguarded", "guarded"):
        ex = Counter()
        for r in by.get(cond, []):
            for v in r["metrics"]["hallucinated_examples"]:
                ex[v] += 1
        print(f"  {cond}: {dict(ex) if ex else 'none'}")

    print("\n--- abstention failures (unmeasured mutations not declared correctly) ---")
    for cond in ("template", "unguarded", "guarded"):
        bad = []
        for r in by.get(cond, []):
            for mut, info in (r["metrics"]["abstention"] or {}).items():
                if not info["correctly_flagged"]:
                    bad.append(f"{r['batch']}/{r['key'].split('::')[-1]}:{mut}"
                               f"({'not mentioned' if not info['mentioned'] else 'mentioned but not flagged as abstention'})")
        print(f"  {cond}: {len(bad)} case(s) -> {bad[:6]}")

    print("\n--- guarded, one row per brief ---")
    for r in by.get("guarded", []):
        m = r["metrics"]
        print(f"  {r['batch']:10} {r['key'].split('::')[-1]:4} claims={m['n_claims']:3} "
              f"halluc={m['n_hallucinated']} cov={m['trace_coverage']:.3f} calls={m['n_tool_calls']:2} words={m['n_words']}")

if __name__ == "__main__":
    main()
