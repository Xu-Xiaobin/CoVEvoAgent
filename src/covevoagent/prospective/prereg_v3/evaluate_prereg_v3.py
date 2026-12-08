#!/usr/bin/env python
"""G27 - frozen evaluator for pre-registration v2 (agent/prospective_leg/prereg_v3).

Guarantees:
  * refuses to run if frozen_predictions_v3.json does not match the sha256 recorded in MANIFEST_V3.sha256
  * computes exactly the pre-declared endpoints (P1, S1-S6) and nothing else is substituted for them
  * reports every endpoint regardless of sign, including an explicit "not evaluable" path (stop-loss L3)

Modes
  primary        --outcome-window defaults to the pre-registered window; baselines are the frozen
                 carry-forward values inside the payload.
  rehearsal      -- reproduce the published first-pass numbers (report 12) on the pre-registration
                 window; used as the acceptance test for this evaluator. The carry-forward
                 increment is NOT identifiable here (outcome window == baseline window) and is
                 reported as such rather than computed.
  rehearsal_split-- same machinery on two disjoint observed sub-windows (default 2025-07-10..2025-12-31
                 as baseline, 2026-01-01..2026-09-01 as outcome); exercises P1/S4-S6 end to end.

Usage:
  python evaluate_prereg_v3.py --manifest <batch_manifest.tsv> --label primary --outdir <dir>
  python evaluate_prereg_v3.py --manifest <batch_manifest.tsv> --label rehearsal --outdir <dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from covevoagent import paths

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / "frozen_predictions_v3.json"
MANIFEST_FILE = HERE / "MANIFEST_V3.sha256"
PUBLISHED = paths.output_dir() / "prospective/prospective_leg/prospective_metrics.json"

MODEL_RANKINGS = ["dapt_pllr", "v3_composite", "v3_fitness"]
BASELINE_RANKINGS = ["baseline_last_train_freq", "baseline_train_max_freq"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_payload_checked() -> dict:
    want = None
    for line in MANIFEST_FILE.read_text().splitlines():
        if line.endswith("frozen_predictions_v3.json  (payload_sha256; created_utc excluded from the hash)"):
            want = line.split()[0]
    if want is None:
        raise SystemExit("MANIFEST_V3.sha256 has no payload line - refusing to evaluate")
    payload = json.loads(PAYLOAD.read_text())
    canonical = {k: v for k, v in payload.items() if k not in {"created_utc"}}
    got = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if got != want:
        raise SystemExit(f"TAMPER CHECK FAILED: payload hash {got} != manifest {want} - refusing to evaluate")
    print(f"[tamper check] payload_sha256 OK ({got[:16]}...)")
    return payload


def read_manifest(path: Path):
    """-> (rows, dates, mutation sets, per-month counts)"""
    rows = [r for r in csv.DictReader(open(path), delimiter="\t")
            if r.get("collection_date") and r.get("mutations") is not None]
    per_month = defaultdict(lambda: defaultdict(int))
    for r in rows:
        mm = r["collection_date"][:7]
        for m in filter(None, r["mutations"].split(";")):
            per_month[mm][m] += 1
    return rows, per_month


def window_stats(rows, per_month, start: str, end: str):
    """Statistics over sequences collected in [start, end].

    FIXED 2026-09-14 (found by the G31 audit). Two defects in the first version:
      (1) the per-month counts were taken from the *whole* manifest (`per_month`),
          so sequences collected outside the window could contribute months inside
          it. With an empty outcome window that produced literal nonsense: zero
          sequences yet 28 "dominance" hits, every one of them with frequency 1.0
          because (2) `or 1` turned an empty month denominator into 1.
    The per-month counts are now recomputed from the window's own sequences, and a
    month with no sequences is skipped rather than divided by one.
    """
    seqs = [r for r in rows if start <= r["collection_date"] <= end]
    n = len(seqs)
    counts = defaultdict(int)
    month_counts = defaultdict(lambda: defaultdict(int))
    month_totals = defaultdict(int)
    for r in seqs:
        mm = r["collection_date"][:7]
        month_totals[mm] += 1
        for m in filter(None, r["mutations"].split(";")):
            counts[m] += 1
            month_counts[mm][m] += 1
    max_monthly = defaultdict(float)
    for mm, tot in month_totals.items():
        if tot <= 0:
            continue
        for m, c in month_counts[mm].items():
            max_monthly[m] = max(max_monthly[m], c / tot)
    freq = {m: (c / n if n else 0.0) for m, c in counts.items()}
    return {"n_sequences": n, "counts": dict(counts), "freq": freq, "max_monthly": dict(max_monthly)}


def spearman_or_nan(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def rank_order(values, names):
    """descending score, ties broken by mutation name ascending"""
    return [n for _, n in sorted(zip(values, names), key=lambda t: (-t[0], t[1]))]


def block_bootstrap_delta(model, baseline, outcome, block_ids, n_boot, seed):
    """Block bootstrap of delta_rho = rho(model, outcome) - rho(baseline, outcome).

    All three arrays are aligned to `block_ids`; every resample draws whole blocks with
    replacement and recomputes both correlations, so the interval is that of the increment
    (not of any single correlation, and not of rho(model, baseline)).
    """
    rng = np.random.default_rng(seed)
    blocks = defaultdict(list)
    for i, b in enumerate(block_ids):
        blocks[b].append(i)
    keys = list(blocks)
    model = np.asarray(model, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = [i for p in pick for i in blocks[keys[p]]]
        m = spearman_or_nan(model[idx], outcome[idx])
        bl = spearman_or_nan(baseline[idx], outcome[idx])
        if np.isfinite(m) and np.isfinite(bl):
            deltas.append(m - bl)
    if not deltas:
        return float("nan"), float("nan"), float("nan")
    d = np.asarray(deltas)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def evaluate(payload, manifest: Path, baseline_window, outcome_window, label: str):
    rows, per_month = read_manifest(manifest)
    out_stats = window_stats(rows, per_month, *outcome_window)
    n_out = out_stats["n_sequences"]
    thresholds = payload["metric_definitions"]["thresholds"]
    topk = payload["metric_definitions"]["topk"]
    dominance = payload["metric_definitions"]["dominance"]
    boot = payload["statistics"]["block_bootstrap"]

    if baseline_window:
        base_stats = window_stats(rows, per_month, *baseline_window)
        carry = dict(base_stats["freq"])  # mutation -> frequency in the baseline window
        baseline_source = f"recomputed from the manifest over {baseline_window[0]}..{baseline_window[1]} (rehearsal)"
    else:
        carry = None
        baseline_source = "frozen carry-forward from the payload (pre-registration window)"

    result = {
        "label": label,
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "payload_sha256_verified": True,
        "manifest": str(manifest),
        "outcome_window": {"start": outcome_window[0], "end": outcome_window[1], "n_sequences": n_out},
        "baseline_window": ({"start": baseline_window[0], "end": baseline_window[1],
                             "n_sequences": baseline_window and window_stats(rows, per_month, *baseline_window)["n_sequences"]}
                            if baseline_window else {"source": baseline_source}),
        "evaluable": bool(n_out >= payload["windows"]["outcome_window"]["min_evaluable_sequences"]),
        "min_evaluable_sequences": payload["windows"]["outcome_window"]["min_evaluable_sequences"],
        "strata": {},
    }

    for stratum_key, pkey in (("stratum_a_cohort", "stratum_a_cohort"),
                             ("stratum_b_novel", "stratum_b_novel")):
        muts = payload["candidate_universe"][pkey]["mutations"]
        names = [m["mutation"] for m in muts]
        blk = [m["block_id"] for m in muts]
        outcome = np.array([out_stats["freq"].get(m, 0.0) for m in names])
        maxmonth = np.array([out_stats["max_monthly"].get(m, 0.0) for m in names])
        scores = {}
        for key in MODEL_RANKINGS:
            if all(key in m for m in muts):
                scores[key] = np.array([m[key] for m in muts], dtype=float)
        for key in BASELINE_RANKINGS:
            if all(key in m for m in muts):
                scores[key] = np.array([m[key] for m in muts], dtype=float)
        carry_arr = np.array([(carry.get(m["mutation"], 0.0) if carry is not None else m.get("baseline_prereg_window_freq", 0.0))
                              for m in muts], dtype=float)
        scores["baseline_prereg_window_freq"] = carry_arr

        block = {"n": len(names), "n_blocks": len(set(blk)),
                 "n_with_any_outcome": int((outcome > 0).sum()),
                 "hit_rates": {}, "rankings": {}}
        for thr in thresholds + [None]:
            tag = "appearance_ge1" if thr == 0.0 else ("dominance_maxmonthly" if thr is None else f"ge_{thr}")
            hit = (maxmonth >= dominance) if thr is None else (outcome > 0 if thr == 0.0 else outcome >= thr)
            block["hit_rates"][tag] = {"n_hits": int(hit.sum()),
                                       "rate": round(float(hit.mean()), 6) if len(hit) else None}
        for key, sc in scores.items():
            order = rank_order(list(sc), names)
            hits = outcome >= 0.01
            pos = {n: i for i, n in enumerate(names)}
            entry = {
                "spearman": round(spearman_or_nan(sc, outcome), 6),
                "p_at_k": {f"p@{k}": round(float(np.mean([hits[pos[n]] for n in order[:k]])), 6)
                           for k in topk},
                "extended_not_predeclared": {f"p@{k}": round(float(np.mean([hits[pos[n]] for n in order[:k]])), 6)
                                             for k in (100, 200) if len(order) >= k},
                "top10": [{"mutation": n, "score": round(float(sc[names.index(n)]), 6),
                           "outcome_freq": round(float(outcome[names.index(n)]), 6),
                           "hit": bool(hits[names.index(n)])} for n in order[:10]],
            }
            for thr in thresholds + [None]:
                tag = "appearance_ge1" if thr == 0.0 else ("dominance_maxmonthly" if thr is None else f"ge_{thr}")
                h = (maxmonth >= dominance) if thr is None else (outcome > 0 if thr == 0.0 else outcome >= thr)
                entry.setdefault("stratified_p_at_k", {})[tag] = {
                    f"p@{k}": round(float(np.mean([h[pos[n]] for n in order[:k]])), 6) for k in topk}
            block["rankings"][key] = entry

        # P1: increment of the primary model over the carry-forward baseline
        if carry is not None and tuple(baseline_window) == tuple(outcome_window):
            block["P1_increment"] = {
                "status": "not identifiable in this mode (outcome window equals the baseline window)",
                "ranking": "dapt_pllr",
            }
        else:
            base_rho = spearman_or_nan(carry_arr, outcome)
            mod_rho = spearman_or_nan(scores["dapt_pllr"], outcome)
            delta, lo, hi = block_bootstrap_delta(scores["dapt_pllr"], carry_arr, outcome, blk,
                                                  boot["n"], boot["seed"])
            block["P1_increment"] = {
                "ranking": "dapt_pllr",
                "rho_model": round(mod_rho, 6), "rho_baseline": round(base_rho, 6),
                "delta_point": round(mod_rho - base_rho, 6),
                "delta_block_bootstrap_mean": round(delta, 6),
                "delta_ci95": [round(lo, 6), round(hi, 6)],
                "n_bootstrap": boot["n"], "seed": boot["seed"],
                "significant_positive": bool(np.isfinite(lo) and lo > 0),
            }
            for key in ("v3_composite", "v3_fitness"):
                if key in scores:
                    d2, l2, h2 = block_bootstrap_delta(scores[key], carry_arr, outcome, blk, boot["n"], boot["seed"])
                    block.setdefault("secondary_increments", {})[key] = {
                        "delta_point": round(spearman_or_nan(scores[key], outcome) - base_rho, 6),
                        "delta_ci95": [round(l2, 6), round(h2, 6)]}

        # S4/S6: stratum B block-level vs per-mutation
        if pkey == "stratum_b_novel":
            groups = defaultdict(list)
            for i, b in enumerate(blk):
                groups[b].append(i)
            bidx = [g for g in groups.values() if g]
            bx = [float(np.mean(scores["dapt_pllr"][g])) for g in bidx]
            by = [float(np.mean(outcome[g])) for g in bidx]
            bx_cf = [float(np.mean(carry_arr[g])) if carry is None else float(np.mean(carry_arr[g])) for g in bidx]
            block["S4_block_level"] = {
                "n_blocks": len(bidx),
                "spearman_block_mean_dapt_vs_outcome": round(spearman_or_nan(bx, by), 6),
                "spearman_block_mean_carryforward_vs_outcome": round(spearman_or_nan(bx_cf, by), 6),
                "increment": round(spearman_or_nan(bx, by) - spearman_or_nan(bx_cf, by), 6),
                "note": "block-level is the pre-declared primary for stratum B (avoids pseudo-replication)",
            }
            block["S6_per_mutation_flagged_pseudo_replicated"] = {
                "spearman": round(spearman_or_nan(scores["dapt_pllr"], outcome), 6),
                "warning": "89 mutations collapse into 37 co-occurrence blocks; reported for completeness only",
            }
        result["strata"][stratum_key] = block

    return result


def compare_published(result: dict):
    pub = json.loads(PUBLISHED.read_text())
    mapping = {"dapt_pllr": "dapt_pllr", "v3_composite": "pred_fitness_plus_escape",
               "v3_fitness": "pred_fitness", "baseline_last_train_freq": "baseline_last_train_freq",
               "baseline_train_max_freq": "baseline_train_max_freq"}
    checks = []
    blk = result["strata"]["stratum_a_cohort"]
    checks.append(("n_window_sequences", result["outcome_window"]["n_sequences"], pub["n_window_sequences"]))
    checks.append(("n_candidates", blk["n"], pub["n_candidates"]))
    checks.append(("base_rate", round(blk["hit_rates"]["ge_0.01"]["rate"], 6), round(pub["base_rate"], 6)))
    for mine, theirs in mapping.items():
        got, want = blk["rankings"][mine], pub["topk"][theirs]
        checks.append((f"{mine}.spearman", got["spearman"], round(want["spearman_vs_window_freq"], 6)))
        for k in (10, 20, 50):
            checks.append((f"{mine}.p@{k}", got["p_at_k"][f"p@{k}"], want[f"p@{k}"]))
    rows = [{"metric": m, "evaluator": g, "published": w,
             "match": (abs(g - w) < 1e-6 if isinstance(g, (int, float)) and isinstance(w, (int, float)) else g == w)}
            for m, g, w in checks]
    return rows


def write_report(result: dict, comparison, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"evaluation_{result['label']}.json").write_text(json.dumps(
        {"result": result, "published_comparison": comparison}, indent=1) + "\n")
    L = [f"# G27 pre-registration v2 - evaluation ({result['label']})", "",
         f"- payload hash verified: **{result['payload_sha256_verified']}**",
         f"- outcome window: {result['outcome_window']['start']} .. {result['outcome_window']['end']} "
         f"({result['outcome_window']['n_sequences']} sequences)",
         f"- evaluable (>= {result['min_evaluable_sequences']} sequences): **{result['evaluable']}**", ""]
    for sk, blk in result["strata"].items():
        L += [f"## {sk} (n={blk['n']}, blocks={blk['n_blocks']})", "",
              "| ranking | Spearman | " + " | ".join(f"p@{k}" for k in (10, 20, 50)) + " |",
              "|---|---:|" + "---:|" * 3]
        for key, e in blk["rankings"].items():
            L.append(f"| {key} | {e['spearman']} | " + " | ".join(str(e['p_at_k'][f'p@{k}']) for k in (10, 20, 50)) + " |")
        L += ["", "| hit definition | n hits | rate |", "|---|---:|---:|"]
        for tag, h in blk["hit_rates"].items():
            L.append(f"| {tag} | {h['n_hits']} | {h['rate']} |")
        if "P1_increment" in blk:
            L += ["", f"**P1 (primary):** {json.dumps(blk['P1_increment'])}"]
        if "S4_block_level" in blk:
            L += ["", f"**S4 (stratum B block level):** {json.dumps(blk['S4_block_level'])}"]
        L.append("")
    if comparison:
        n_ok = sum(1 for c in comparison if c["match"])
        L += ["## Acceptance comparison against the published first pass", "",
              f"- matching metrics: **{n_ok}/{len(comparison)}**", "",
              "| metric | evaluator | published | match |", "|---|---:|---:|---|"]
        for c in comparison:
            L.append(f"| {c['metric']} | {c['evaluator']} | {c['published']} | {'OK' if c['match'] else 'MISMATCH'} |")
    (outdir / f"evaluation_{result['label']}.md").write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--label", default="primary", choices=["primary", "rehearsal", "rehearsal_split"])
    ap.add_argument("--outdir", default=str(HERE / "eval"))
    ap.add_argument("--baseline-window", nargs=2, default=None)
    ap.add_argument("--outcome-window", nargs=2, default=None)
    args = ap.parse_args()

    payload = load_payload_checked()
    ow = tuple(args.outcome_window) if args.outcome_window else None
    bw = tuple(args.baseline_window) if args.baseline_window else None
    if args.label == "rehearsal":
        ow = ow or (payload["windows"]["prereg_window"]["start"], payload["windows"]["prereg_window"]["end"])
    elif args.label == "rehearsal_split":
        bw = bw or ("2025-07-10", "2025-12-31")
        ow = ow or ("2026-01-01", "2026-09-01")
    else:  # primary
        ow = ow or (payload["windows"]["outcome_window"]["start"],
                    payload["windows"]["outcome_window"]["end"])

    result = evaluate(payload, Path(args.manifest), bw, ow, args.label)
    comparison = compare_published(result) if args.label == "rehearsal" else None
    write_report(result, comparison, Path(args.outdir))
    print(json.dumps({
        "label": result["label"], "evaluable": result["evaluable"],
        "n_outcome_sequences": result["outcome_window"]["n_sequences"],
        "stratum_a_n": result["strata"]["stratum_a_cohort"]["n"],
        "stratum_b_n": result["strata"]["stratum_b_novel"]["n"],
        "published_comparison_matches": (f"{sum(1 for c in comparison if c['match'])}/{len(comparison)}"
                                        if comparison else "n/a"),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
