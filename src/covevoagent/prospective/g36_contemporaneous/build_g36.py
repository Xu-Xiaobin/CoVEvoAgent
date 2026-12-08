#!/usr/bin/env python
"""G36 step 1 - build the frozen universe: windows, expected-visibility weights, weighted
frequencies (whole-window, per-week, max-weekly), the G27-style phi>=0.9 blocks over W1, and the
rare cohort. Writes g36_universe.json. Outcome frequencies ARE computed here (by design: the
protocol was frozen and committed first), but every endpoint is defined in PROTOCOL.md.
"""
from __future__ import annotations

import json
import math
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from covevoagent import paths

HERE = Path(__file__).resolve().parent
MANIFEST = paths.output_dir() / "prospective/prospective_leg/full_export/g16/batch_manifest.tsv"
SCORES = paths.output_dir() / "prospective/prospective_leg/full_export/g16/scores.tsv"
LAG = paths.output_dir() / "prospective/prospective_leg/g29_frequency_forecast/availability_counts.pkl"
PAYLOAD = paths.output_dir() / "prospective/prospective_leg/prereg_v2/frozen_predictions_v2.json"
EPOCH = date(1970, 1, 1)

W1 = ("2025-07-10", "2025-12-31")
W2_PRIMARY = ("2026-01-01", "2026-07-31")
W2_FULL = ("2026-01-01", "2026-09-01")
W1S = ("2025-07-10", "2025-09-30")
W2S = ("2025-10-01", "2026-07-31")
BLOCK_PHI = 0.9
RARE = 0.01
GROWTH_WEEKS = 8
GROWTH_CLAMP = 1.5


def wk(d: date) -> int:
    return (d - EPOCH).days // 7


def load() -> tuple[pd.DataFrame, dict, dict]:
    df = pd.read_csv(MANIFEST, sep="\t", dtype=str,
                     usecols=["sequence_id", "collection_date", "lineage", "qc_status", "mutations"])
    df["d"] = pd.to_datetime(df["collection_date"]).dt.date
    df["w"] = df["d"].map(wk)
    df["muts"] = df["mutations"].fillna("").map(lambda s: tuple(x for x in s.split(";") if x))
    scores = {r["mutation"]: r for r in pd.read_csv(SCORES, sep="\t", dtype=str).to_dict("records")}
    return df, scores, json.loads(PAYLOAD.read_text())


def availability(T: date) -> dict:
    """Week-marginal expected visibility P(lag <= wk(T)-c | c) from the G29 lag table."""
    counts = pickle.load(open(LAG, "rb"))["counts"]
    wT = wk(T)
    tot: dict = {}
    av: dict = {}
    for (c, l, _lid), n in counts.items():
        tot[c] = tot.get(c, 0) + n
        if l <= wT - c:
            av[c] = av.get(c, 0) + n
    return {c: (av.get(c, 0) / tot[c] if tot[c] else 0.0) for c in tot}


def cooccurrence_blocks(seqs, mutations, phi=BLOCK_PHI):
    """Union-find blocks over phi >= threshold (identical rule to G27's build_prereg_v2.py)."""
    idx = {m: i for i, m in enumerate(mutations)}
    M = np.zeros((len(seqs), len(mutations)), dtype=np.int8)
    for i, ms in enumerate(seqs):
        for m in ms:
            if m in idx:
                M[i, idx[m]] = 1
    if len(mutations) < 2:
        return [[m] for m in mutations]
    C = np.corrcoef(M.astype(float), rowvar=False)
    parent = list(range(len(mutations)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(mutations)):
        for j in range(i + 1, len(mutations)):
            if np.isfinite(C[i, j]) and C[i, j] >= phi:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    groups: dict = {}
    for i in range(len(mutations)):
        groups.setdefault(find(i), []).append(mutations[i])
    return sorted((sorted(v) for v in groups.values()), key=lambda b: (-len(b), b[0]))


def frequencies(sub: pd.DataFrame, muts: list[str], weights: np.ndarray | None) -> dict:
    """Weighted frequency of every mutation in `muts` over `sub`; also per-week and max-weekly."""
    w = np.ones(len(sub)) if weights is None else weights
    tot = float(w.sum())
    carriers = {m: 0.0 for m in muts}
    for si, ms in enumerate(sub["muts"].to_numpy()):
        wi = w[si]
        for m in ms:
            if m in carriers:
                carriers[m] += wi
    freq = {m: (carriers[m] / tot if tot else 0.0) for m in muts}
    weekly: dict = {m: {} for m in muts}
    wk_tot: dict = {}
    for si, (week, ms) in enumerate(zip(sub["w"].to_numpy(), sub["muts"].to_numpy())):
        wi = w[si]
        wk_tot[week] = wk_tot.get(week, 0.0) + wi
        for m in ms:
            if m in weekly:
                weekly[m][week] = weekly[m].get(week, 0.0) + wi
    for m in muts:
        weekly[m] = {k: (v / wk_tot[k] if wk_tot[k] else 0.0) for k, v in weekly[m].items()}
    max_weekly = {m: (max(weekly[m].values()) if weekly[m] else 0.0) for m in muts}
    return {"freq": freq, "weekly": weekly, "max_weekly": max_weekly, "total_weight": tot}


def logit_slope(weekly: dict, weeks: list[int], clamp=GROWTH_CLAMP) -> float:
    """OLS slope of logit(weighted weekly frequency) over the last GROWTH_WEEKS weeks of the window."""
    xs, ys = [], []
    for w in weeks[-GROWTH_WEEKS:]:
        f = weekly.get(w)
        if f is None:
            continue
        n_eff = 1.0
        p = min(max(f, 0.5 * n_eff / 1000.0), 1 - 0.5 * n_eff / 1000.0)   # pseudo-count guard
        xs.append(w)
        ys.append(math.log(p / (1 - p)))
    if len(xs) < 2:
        return 0.0
    x = np.array(xs, dtype=float)
    y = np.array(ys, dtype=float)
    slope = float(np.polyfit(x - x.mean(), y, 1)[0])
    return float(max(-clamp, min(clamp, slope)))


def main() -> int:
    df, scores, payload = load()
    zref = payload["z_references"]
    w1 = df[(df.d >= date.fromisoformat(W1[0])) & (df.d <= date.fromisoformat(W1[1]))].reset_index(drop=True)
    w2p = df[(df.d >= date.fromisoformat(W2_PRIMARY[0])) & (df.d <= date.fromisoformat(W2_PRIMARY[1]))]
    w2f = df[(df.d >= date.fromisoformat(W2_FULL[0])) & (df.d <= date.fromisoformat(W2_FULL[1]))]
    w1s = df[(df.d >= date.fromisoformat(W1S[0])) & (df.d <= date.fromisoformat(W1S[1]))].reset_index(drop=True)
    w2s = df[(df.d >= date.fromisoformat(W2S[0])) & (df.d <= date.fromisoformat(W2S[1]))]
    assert not (set(w1["sequence_id"]) & set(w2f["sequence_id"])), "L5 violation: W1/W2 overlap"

    avail = availability(date.fromisoformat(W1[1]))
    weights = np.array([avail.get(int(w), 0.0) for w in w1["w"].to_numpy()], dtype=float)

    muts = sorted({m for ms in w1["muts"] for m in ms})
    f1 = frequencies(w1, muts, weights)
    f1_unw = frequencies(w1, muts, None)
    f2 = frequencies(w2p, muts, None)
    f2_full = frequencies(w2f, muts, None)
    weeks = sorted(set(int(x) for x in w1["w"]))

    blocks = cooccurrence_blocks(w1["muts"].tolist(), muts)
    block_of = {m: bi for bi, b in enumerate(blocks) for m in b}

    # ---- secondary origin T' = 2025-09-30 ----
    avail_s = availability(date.fromisoformat(W1S[1]))
    weights_s = np.array([avail_s.get(int(w), 0.0) for w in w1s["w"].to_numpy()], dtype=float)
    muts_s = sorted({m for ms in w1s["muts"] for m in ms})
    f1s = frequencies(w1s, muts_s, weights_s)
    f2s = frequencies(w2s, muts_s, None)

    rows = []
    for m in muts:
        s = scores.get(m)
        if s is None:
            continue
        # scores.tsv column -> frozen z-reference key (payload uses the bare head names)
        ZMAP = {"v3_ACE2_binding": "ACE2_binding", "v3_RBD_expression": "RBD_expression",
                "v3_LY_CoV1404_escape": "LY_CoV1404_escape"}

        def z(col):
            ref = zref[ZMAP[col]]
            return (float(s[col]) - ref["mean"]) / ref["std"]

        fit_z = z("v3_ACE2_binding") + z("v3_RBD_expression")
        comp_z = fit_z + z("v3_LY_CoV1404_escape")
        rows.append({
            "mutation": m, "block_id": block_of[m],
            "dapt_pllr": float(s["dapt_pllr"]), "raw_pllr": float(s["raw_pllr"]),
            "v3_fitness_z": round(fit_z, 6), "v3_composite_z": round(comp_z, 6),
            "freq_w1": f1["freq"][m], "freq_w1_unweighted": f1_unw["freq"][m],
            "max_weekly_w1": f1["max_weekly"][m],
            "growth": logit_slope(f1["weekly"][m], weeks),
            "freq_w2": f2["freq"][m], "freq_w2_full": f2_full["freq"][m],
            "max_weekly_w2": f2["max_weekly"][m],
            "gain": f2["max_weekly"][m] - f1["max_weekly"][m],
        })
    rare = [r["mutation"] for r in rows if r["freq_w1"] < RARE]

    sec_rows = []
    for m in muts_s:
        sec_rows.append({"mutation": m, "freq_w1": f1s["freq"][m], "freq_w2": f2s["freq"][m],
                         "max_weekly_w1": f1s["max_weekly"][m], "max_weekly_w2": f2s["max_weekly"][m],
                         "growth": logit_slope(f1s["weekly"][m], sorted(set(int(x) for x in w1s["w"])))})

    out = {
        "design": {
            "question": "does the frozen ranking add anything to carry-forward prevalence when the candidate "
                        "universe is defined by contemporaneous observations (so the 2026 risers are in-universe)?",
            "rung": 3,
            "windows": {"W1": list(W1), "W2_primary": list(W2_PRIMARY), "W2_full": list(W2_FULL),
                        "W1_secondary": list(W1S), "W2_secondary": list(W2S)},
            "n_sequences": {"W1": int(len(w1)), "W2_primary": int(len(w2p)), "W2_full": int(len(w2f))},
            "n_mutations": {"W1": len(muts), "rare_cohort": len(rare)},
            "availability": "week-marginal expected visibility P(lag <= wk(T)-c | c) from the G29 lag table",
            "effective_W1_sample_size": round(float(weights.sum()), 1),
            "weights_by_week": {str(w): round(float(avail.get(w, 0.0)), 6) for w in weeks},
            "rare_rule": f"weighted W1 frequency < {RARE}",
            "growth_rule": f"logit slope over the last {GROWTH_WEEKS} weeks of W1, clamped to ±{GROWTH_CLAMP}",
            "blocks": {"rule": f"phi >= {BLOCK_PHI} co-occurrence over W1 sequences (union-find)",
                       "n_blocks": len(blocks), "largest": max((len(b) for b in blocks), default=0),
                       "sizes_top10": sorted((len(b) for b in blocks), reverse=True)[:10]},
        },
        "candidates": rows,
        "rare_cohort": rare,
        "secondary_origin": {"T": W1S[1], "rows": sec_rows},
    }
    (HERE / "g36_universe.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"W1": len(w1), "W2p": len(w2p), "universe": len(muts), "rare": len(rare),
                      "blocks": len(blocks), "effective_n": round(float(weights.sum()), 1),
                      "rare_freq_w2_hits": sum(1 for r in rows if r["mutation"] in set(rare) and r["freq_w2"] >= 0.01)},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
