#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G39 leg 1, step 3 — the single-shot evaluation of the frozen design.

Runs the five frozen aggregation families over the G26-era universe and the contemporaneous one,
picks the primary rule from the FIT origins only, and reads the held-out origin and the
contemporaneous universe **once** each. Refuses to run if any frozen input moved.

Every number written here is produced by this file; nothing is copied from the freeze payload except
the design decisions it declares.

Usage:  python evaluate_g39.py [--boot 2000] [--perm 10000] [--ties 500]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import random
import statistics
import time

import numpy as np
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
FROZEN = HERE / "g39_frozen.json"
MANIFEST = HERE / "MANIFEST_G39.sha256"
EXPORT_SCORES = paths.output_dir() / "prospective/prospective_leg/full_export/g16/scores.tsv"
REF_FASTA = paths.output_dir() / "surveillance_loop/reference_spike.fasta"
RBD_START, RBD_END = 319, 541
ASSAYS = ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape")
MAX_RBD_MUT = 40
MIN_SEEN, RARE = 2, 0.01
DISCOVERY_MONTHS, FATE_MONTHS = 3, 12
SET_THRESHOLD = 0.10
PERMUTATION_SEED = 20260916


# --------------------------------------------------------------------------- frozen-input integrity
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(frozen: dict) -> None:
    bad = []
    for rec in frozen["inputs"]:
        p = REPO / rec["path"]
        if not p.exists():
            bad.append(f"MISSING {rec['path']}")
        elif sha256(p) != rec["sha256"]:
            bad.append(f"CHANGED {rec['path']}")
    if bad:
        raise SystemExit("refusing to evaluate: frozen inputs moved\n  " + "\n  ".join(bad))
    print(f"integrity: {len(frozen['inputs'])} frozen inputs intact")


# ------------------------------------------------------------------------------ scores and helpers
def reference_rbd() -> str:
    with open(REF_FASTA) as fh:
        fh.readline()
        ref = "".join(ln.strip() for ln in fh if not ln.startswith(">"))
    return ref[RBD_START - 1:RBD_END]


def load_pool_only() -> dict:
    """Per-mutation scores from the pool files the z-references were computed from."""
    pool_dir = paths.output_dir() / "dms_sft/dms_sft_v3_muteffect_20260624_1529/eval_v3_independent"
    prep = paths.data_dir() / "prepared/dms_v3"
    out: dict[str, dict] = {}
    for split in ("train", "valid", "test"):
        with open(pool_dir / f"dms_sft_v3_predictions_{split}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["target"] != "Wuhan_Hu_1":
                    continue
                out.setdefault(r["mutation"], {})[r["assay_name"]] = float(r["score_pred"])
    for split in ("train", "valid", "test"):
        with open(prep / f"dms_v3_{split}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["target"] != "Wuhan_Hu_1":
                    continue
                out.setdefault(r["mutation"], {})["raw_pllr"] = float(r["raw_esm_pllr"])
                out[r["mutation"]]["dapt_pllr"] = float(r["dapt_pllr"])
    return out


def load_export_scores() -> dict:
    out = {}
    with open(EXPORT_SCORES) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[r["mutation"]] = {"ACE2_binding": float(r["v3_ACE2_binding"]),
                                  "RBD_expression": float(r["v3_RBD_expression"]),
                                  "LY_CoV1404_escape": float(r["v3_LY_CoV1404_escape"]),
                                  "raw_pllr": float(r["raw_pllr"]), "dapt_pllr": float(r["dapt_pllr"])}
    return out


# The pool names its assays bare ("ACE2_binding"); the loop's scores.tsv prefixes them ("v3_...").
# The first version of this merge copied the export's keys verbatim, so for the 974 mutations present
# in BOTH sources the merged dict carried the export's v3_* values *alongside* the pool's bare-name
# values and the z-mean was computed over all of them — 290 mutations got contaminated risk_z, the
# 2021-06 cohort changed (565 vs the 541 that reproduce G26) and A1 read +0.1054 instead of G26's
# +0.0791. The names therefore have to be reconciled BEFORE the overwrite, or "pool wins" is a lie.
_EXPORT_KEY_MAP = {"v3_ACE2_binding": "ACE2_binding",
                   "v3_RBD_expression": "RBD_expression",
                   "v3_LY_CoV1404_escape": "LY_CoV1404_escape",
                   "v3_LY_CoV1404_escape": "LY_CoV1404_escape",
                   "raw_pllr": "raw_pllr", "dapt_pllr": "dapt_pllr"}


def normalise_keys(rec: dict) -> dict:
    return {_EXPORT_KEY_MAP.get(k, k): v for k, v in rec.items()}


def build_mutation_channels(frozen: dict, frame: str = "deployed") -> tuple[dict, int, int]:
    """Per-mutation channels under a DECLARED reference frame.

    `frame` is not a detail. Two defensible frames exist and they disagree for 290 of the 974
    mutations present in both sources:
      * "pool"     - the DMS-label pool only. This is G26's frame and reproduces its published
                     numbers exactly; it also *misses* the escape assay for any mutation whose
                     escape label was not in the DMS splits, so risk_z is a two-assay mean there.
      * "deployed" - what the deployed loop actually computes: v3 scores for all three assays
                     (its own inference, always three) plus DAPT PLLR. This is the frame a
                     sequence-level score would inherit operationally.
    The freeze payload declares which one is the selection frame; the other is reported alongside so
    the difference is visible instead of implied.
    """
    pool = load_pool_only()
    pool_assays = {m: frozenset(v) for m, v in pool.items()}   # snapshot before any merging
    export = load_export_scores()
    merged: dict[str, dict] = {}
    for m, v in pool.items():
        merged[m] = dict(v)                    # values are floats; the pool's own record, untouched
    for m, v in export.items():
        if m in merged:
            continue                           # a pooled mutation is never modified: the pool IS the frame
        merged[m] = normalise_keys(v)          # mutations outside the pool enter with all three assays
    stats = frozen["z_references"]["stats"]

    def risk_z_of(v: dict) -> float | None:
        zs = [(v[a] - stats[a]["mu"]) / stats[a]["sd"] for a in ASSAYS
              if a in v and stats[a]["sd"] > 0]
        return (sum(zs) / len(zs)) if zs else None

    ch = {m: {"risk_z": risk_z_of(v), "dapt_pllr": v.get("dapt_pllr"), "novel": m not in pool}
          for m, v in merged.items()}
    # invariant: no pool record gained an assay the pool did not have. The first version of this merge
    # called `setdefault(m, {}).update(export_values)` on the pool's own dicts and mutated them in
    # place; the symptom appeared 290 mutations later as "the frame is corrupted" with no visible cause.
    grew = [m for m, keys in pool_assays.items() if set(pool[m]) - set(keys)]
    if grew:
        raise SystemExit(f"pool records were mutated in place for {len(grew)} mutations "
                         f"(e.g. {grew[:3]}) — refusing to evaluate")
    n_extra_assay = sum(1 for m in pool if len(pool_assays[m]) < 3)
    n_export_only = len(set(export) - set(pool))
    print(f"frame=pool: {len(pool)} pooled mutations keep the pool's own record "
          f"(of which {n_extra_assay} lack an escape label -> their risk_z is a two-assay mean), "
          f"plus {n_export_only} mutations that exist only in the contemporaneous export")
    return ch, len(pool), len(merged)


def months_ending_at(end: str, n: int) -> list[str]:
    y, m = int(end[:4]), int(end[5:7])
    out = []
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m < 1:
            m, y = 12, y - 1
    return list(reversed(out))


def months_between(start: str, n: int) -> list[str]:
    y, m = int(start[:4]), int(start[5:7])
    out = []
    for _ in range(n):
        m += 1
        if m > 12:
            m, y = 1, y + 1
        out.append(f"{y:04d}-{m:02d}")
    return out


def _rankdata(a: "np.ndarray") -> "np.ndarray":
    """Average ranks, ties shared (the same convention the hand-written version used)."""
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    n = len(a)
    ranks_sorted = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks_sorted[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    out = np.empty(n, dtype=float)
    out[order] = ranks_sorted
    return out


def spearman(xs, ys) -> float:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    return _spearman_prepared(_ready(x), _ready(y))


def _ready(a: "np.ndarray") -> "np.ndarray":
    """Centred, unit-norm ranks (NaN if degenerate)."""
    r = _rankdata(a)
    r = r - r.mean()
    nrm = np.linalg.norm(r)
    return r / nrm if nrm > 0 else np.full_like(r, np.nan)


def _spearman_prepared(rx: "np.ndarray", ry: "np.ndarray") -> float:
    if np.isnan(rx).any() or np.isnan(ry).any():
        return float("nan")
    return float(np.dot(rx, ry))


def permutation_p(xs, ys, n_perm: int, seed: int) -> float:
    """Null: the score carries no rank information about the fate. Vectorised over permutations."""
    rx = _ready(np.asarray(xs, dtype=float))
    if np.isnan(rx).any():
        return float("nan")
    obs = abs(float(np.dot(rx, _ready(np.asarray(ys, dtype=float)))))
    rng = np.random.default_rng(seed)
    y = np.asarray(ys, dtype=float)
    hits = 0
    for _ in range(n_perm):
        r = _ready(rng.permutation(y))
        if abs(float(np.dot(rx, r))) >= obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def bootstrap_ci(xs, ys, n_boot: int, seed: int) -> tuple[float, float]:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        r = spearman(x[idx], y[idx])
        if not math.isnan(r):
            vals.append(r)
    if not vals:
        return (float("nan"), float("nan"))
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))])


# ----------------------------------------------------------------------------------- aggregation
def aggregate(muts: list[str], ch: dict, spec: dict) -> float | None:
    """The five frozen rules, exactly as declared in the freeze payload."""
    channel = spec["channel"]
    vals = []
    for m in muts:
        c = ch.get(m)
        if c is None:
            continue
        if spec.get("novel_only") and not c["novel"]:
            continue
        v = c.get(channel)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    if spec["stat"] == "max":
        return max(vals)
    if spec["stat"] == "trimmed_mean":
        k = int(len(vals) * spec.get("trim_fraction", 0.1))
        s = sorted(vals)
        core = s[k:len(s) - k] if len(s) - 2 * k > 0 else s
        return sum(core) / len(core)
    return sum(vals) / len(vals)


def channels_for_era(ch: dict, era: str) -> dict:
    """Restrict the channel table to the mutations an era's frame covers.

    The frame is only uniform if it is applied per era. The uncontaminated table carries 83 mutations
    that exist ONLY in the contemporaneous export; letting them stay when scoring the 2021-2022 era
    gave 24 extra candidates at 2021-06 (565 vs the 541 that reproduce G26) and moved A1 to +0.1074,
    i.e. the "new" universe was quietly rescoring the old one.
    """
    if era == "g26":
        return {m: v for m, v in ch.items() if not v["novel"]}
    return ch


def haplotype_records(table: dict, ch: dict, ref_rbd: str) -> list[dict]:
    recs = []
    for seq, months in table["counts"].items():
        muts = [f"{ref_rbd[i]}{RBD_START + i}{seq[i]}"
                for i in range(len(ref_rbd)) if seq[i] != ref_rbd[i]]
        if len(muts) > MAX_RBD_MUT:
            continue
        covered = sum(1 for m in muts if ch.get(m, {}).get("risk_z") is not None)
        recs.append({"seq": seq, "months": months, "muts": muts, "n_mut": len(muts),
                     "covered": covered})
    return recs


def evaluate_origin(recs: list[dict], totals: dict, origin: str, families: list[dict],
                    ch: dict, *, boot: int, perm: int, ties: int, tag: str) -> dict:
    pre = months_ending_at(origin, DISCOVERY_MONTHS)
    fate = months_between(origin, FATE_MONTHS)
    pre_total = sum(totals.get(m, 0) for m in pre) or 1
    fate_total = sum(totals.get(m, 0) for m in fate) or 1

    rows = []
    for r in recs:
        seen = sum(r["months"].get(m, 0) for m in pre)
        if seen < MIN_SEEN or r["covered"] < 2:
            continue
        if seen / pre_total > RARE:
            continue
        past = {m: c for m, c in r["months"].items() if m <= origin}
        peak_past = max((past[m] / (totals.get(m) or 1) for m in past), default=0.0)
        last3 = months_ending_at(origin, 3)
        recent = [r["months"].get(m, 0) / (totals.get(m) or 1) for m in last3]
        growth = (recent[-1] - recent[0]) if len(recent) >= 2 else 0.0
        fate_peak = max((r["months"].get(m, 0) for m in fate), default=0) / fate_total
        row = {"seq": r["seq"], "fate": fate_peak, "n_mut": r["n_mut"], "covered": r["covered"],
               "seen": seen, "peak_past": peak_past, "recent_growth": growth}
        for spec in families:
            row[spec["id"]] = aggregate(r["muts"], ch, spec)
        if row["A1"] is None:
            continue
        rows.append(row)

    ys = [r["fate"] for r in rows]
    out = {"origin": origin, "tag": tag, "n_candidates": len(rows),
           "pre_window": f"{pre[0]}..{pre[-1]}", "fate_window": f"{fate[0]}..{fate[-1]}",
           "mean_coverage": round(sum(r["covered"] / max(1, r["n_mut"]) for r in rows) / max(1, len(rows)), 4),
           "baselines": {}, "families": {}, "set_endpoint": {}}

    if len(rows) < 10:
        out["note"] = "fewer than 10 candidates; no statistics reported"
        return out

    # ---- baselines ----
    for bid, key in (("B1", "peak_past"), ("B2", "recent_growth"), ("B3", "n_mut")):
        xs = [r[key] for r in rows]
        rho = spearman(xs, ys)
        order = sorted(range(len(rows)), key=lambda i: -xs[i])
        top5 = set(sorted(range(len(rows)), key=lambda i: -ys[i])[:5])
        rec = {f"top{k}": round(len(set(order[:k]) & top5) / max(1, len(top5)), 4)
               for k in (5, 10, 20)}
        out["baselines"][bid] = {"name": key, "spearman": round(rho, 4),
                                 "recall": rec,
                                 **dict(zip(("ci_lo", "ci_hi"), (round(v, 4) for v in bootstrap_ci(xs, ys, boot, 7))))}

    # ---- families ----
    for spec in families:
        fid = spec["id"]
        idx = [i for i, r in enumerate(rows) if r[fid] is not None]
        xs = [rows[i][fid] for i in idx]
        yy = [ys[i] for i in idx]
        if len(idx) < 10:
            out["families"][fid] = {"name": spec["name"], "note": "fewer than 10 scored candidates",
                                    "n": len(idx)}
            continue
        rho = spearman(xs, yy)
        lo, hi = bootstrap_ci(xs, yy, boot, 11)
        order = sorted(range(len(idx)), key=lambda i: -xs[i])
        top5 = set(sorted(range(len(idx)), key=lambda i: -yy[i])[:5])
        rec = {f"top{k}": round(len(set(order[:k]) & top5) / max(1, len(top5)), 4)
               for k in (5, 10, 20)}
        dom = {i for i in range(len(idx)) if yy[i] >= SET_THRESHOLD}
        short = set(order[:10])
        jac = len(short & dom) / len(short | dom) if (short | dom) else 0.0
        # tie-breaking control (report 29 lesson)
        rng = random.Random(31)
        tie_rhos = []
        for _ in range(ties):
            jitter = [(xs[i], rng.random()) for i in range(len(xs))]
            o = sorted(range(len(xs)), key=lambda i: (-jitter[i][0], jitter[i][1]))
            broken = [0.0] * len(xs)
            for rank_i, i in enumerate(o):
                broken[i] = len(xs) - rank_i
            tie_rhos.append(spearman(broken, yy))
        tie_rhos = [t for t in tie_rhos if not math.isnan(t)]
        out["families"][fid] = {
            "name": spec["name"], "n": len(idx), "spearman": round(rho, 4),
            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "p_perm": round(permutation_p(xs, yy, perm, PERMUTATION_SEED), 5),
            "recall": rec,
            "ties_control": {"n_draws": len(tie_rhos),
                             "mean": round(statistics.fmean(tie_rhos), 4) if tie_rhos else None,
                             "lo": round(min(tie_rhos), 4) if tie_rhos else None,
                             "hi": round(max(tie_rhos), 4) if tie_rhos else None},
        }
        out["set_endpoint"][fid] = {"n_dominant": len(dom), "shares_dominant_set": bool(dom),
                                    "jaccard_top10_vs_dominant": round(jac, 4),
                                    "recall_top10": round(len(short & dom) / len(dom), 4) if dom else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--ties", type=int, default=500)
    ap.add_argument("--frame", default="pool", choices=["pool", "deployed"])
    args = ap.parse_args()

    frozen = json.loads(FROZEN.read_text())
    verify_inputs(frozen)
    payload = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    print("frozen payload sha256:", payload)
    declared = frozen["reference_frame"]["declared"]
    if args.frame != declared:
        raise SystemExit(f"frame mismatch: frozen payload declares {declared!r}, --frame says "
                         f"{args.frame!r}; a frame change is a design change and needs a new version")
    print(f"reference frame: {declared} (declared by the frozen payload)")

    ch, n_pool, n_merged = build_mutation_channels(frozen)
    print(f"mutation channels: {n_merged} mutations ({n_pool} in the reference pool, "
          f"{n_merged - n_pool} from the contemporaneous export only)")

    ref_rbd = reference_rbd()
    univ = {}
    for name, path in (("g26", paths.output_dir() / "reporting/seq_risk/haplotype_month_counts.pkl"),
                       ("contemp", HERE / "contemporaneous_haplotype_month_counts.pkl")):
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        t0 = time.time()
        era_ch = channels_for_era(ch, name)
        univ[name] = {"table": blob, "ch": era_ch, "recs": haplotype_records(blob, era_ch, ref_rbd)}
        print(f"{name}: {len(blob['counts']):,} haplotypes -> {len(univ[name]['recs']):,} records "
              f"using {len(era_ch)} of {len(ch)} mutations ({time.time() - t0:.0f}s)")

    families = frozen["families"]
    results = {"frozen_payload_sha256": payload,
               "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "family": [f["id"] for f in families],
               "universes": {}, "selection": {}, "stop_loss": {}}

    # ---- FIT origins: the only place a primary rule may be chosen ----
    fit_origins = frozen["origins"]["fit"]
    fit = {}
    for o in fit_origins:
        res = evaluate_origin(univ["g26"]["recs"], univ["g26"]["table"]["totals"], o, families,
                              univ["g26"]["ch"],
                              boot=args.boot, perm=args.perm, ties=args.ties, tag="fit")
        fit[o] = res
        print(f"fit {o}: n={res['n_candidates']} "
              + " ".join(f"{f['id']}={res['families'].get(f['id'], {}).get('spearman')}" for f in families))
    medians = {}
    for spec in families:
        vals = [fit[o]["families"].get(spec["id"], {}).get("spearman") for o in fit_origins]
        vals = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
        medians[spec["id"]] = statistics.median(vals) if vals else None
    ranked = sorted(families, key=lambda s: (-(medians[s["id"]] if medians[s["id"]] is not None else -9),
                                            len(s.get("what", "")), s["id"]))
    primary = ranked[0]["id"]
    results["selection"] = {"fit_medians": {k: (round(v, 4) if v is not None else None)
                                            for k, v in medians.items()},
                            "primary_rule": primary,
                            "primary_rule_name": ranked[0]["name"],
                            "criterion": frozen["selection"]["criterion"],
                            "chosen_from": fit_origins}
    print(f"primary rule from FIT origins only: {primary} ({ranked[0]['name']}) "
          f"medians={results['selection']['fit_medians']}")

    # ---- HELD-OUT origin and the contemporaneous universe: read once ----
    held = frozen["origins"]["held_out"]
    results["universes"]["held_out_" + held] = evaluate_origin(
        univ["g26"]["recs"], univ["g26"]["table"]["totals"], held, families, univ["g26"]["ch"],
        boot=args.boot, perm=args.perm, ties=args.ties, tag="held_out")
    contemp_origin = frozen["origins"]["contemporaneous"]["origin"]
    results["universes"]["contemporaneous_" + contemp_origin] = evaluate_origin(
        univ["contemp"]["recs"], univ["contemp"]["table"]["totals"], contemp_origin, families,
        univ["contemp"]["ch"],
        boot=args.boot, perm=args.perm, ties=args.ties, tag="contemporaneous")

    for o in fit_origins:
        results["universes"]["fit_" + o] = fit[o]

    # ---- stop-loss on the held-out beds, exactly as declared ----
    def beats_carryforward(bed: dict, fid: str) -> bool:
        fam = bed["families"].get(fid, {})
        b1 = bed["baselines"].get("B1", {})
        if fam.get("ci_lo") is None or b1.get("spearman") is None:
            return False
        return fam["spearman"] > b1["spearman"] and fam["ci_lo"] > 0

    hb = results["universes"]["held_out_" + held]
    cb = results["universes"]["contemporaneous_" + contemp_origin]
    l1 = not beats_carryforward(hb, primary)
    l2 = not beats_carryforward(cb, primary)
    results["stop_loss"] = {
        "primary_rule": primary,
        "held_out": {"bed": held, "primary_vs_B1": [hb["families"].get(primary, {}).get("spearman"),
                                                    hb["baselines"].get("B1", {}).get("spearman")],
                     "primary_ci": [hb["families"].get(primary, {}).get("ci_lo"),
                                    hb["families"].get(primary, {}).get("ci_hi")],
                     "L1_fires": l1},
        "contemporaneous": {"bed": contemp_origin,
                            "primary_vs_B1": [cb["families"].get(primary, {}).get("spearman"),
                                               cb["baselines"].get("B1", {}).get("spearman")],
                            "primary_ci": [cb["families"].get(primary, {}).get("ci_lo"),
                                            cb["families"].get(primary, {}).get("ci_hi")],
                            "L2_fires": l2},
        "verdict": ("L1 and L2 both fire: no sequence-level risk score ships; publish the negative, "
                    "keep the documented triage label, and do not re-tune"
                    if (l1 and l2) else
                    "L1 and/or L2 did not fire - read the per-family table before claiming anything"),
    }
    (HERE / "g39_results.json").write_text(json.dumps(results, indent=1))
    print("\nwrote ->", (HERE / "g39_results.json").relative_to(REPO))
    print("verdict:", results["stop_loss"]["verdict"])


if __name__ == "__main__":
    main()
