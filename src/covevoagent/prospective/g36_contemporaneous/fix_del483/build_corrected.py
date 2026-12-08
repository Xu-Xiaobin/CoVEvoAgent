#!/usr/bin/env python
"""G36 correction step 2 - rebuild the universe, weights, frequencies and blocks from corrected tokens.

Same rules as the frozen G36 protocol (W1 2025-07-10..2025-12-31, W2 2026-01-01..2026-07-31, week-marginal
availability weights, rare cohort < 1%, phi >= 0.9 blocks); only the substitution labels are corrected.
"""
from __future__ import annotations

import json
import math
import pickle
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from covevoagent import paths

HERE = Path(__file__).resolve().parent
TOKENS = HERE / "tokens_corrected.tsv"
LAG = paths.output_dir() / "prospective/prospective_leg/g29_frequency_forecast/availability_counts.pkl"
EPOCH = date(1970, 1, 1)
W1 = ("2025-07-10", "2025-12-31")
W2 = ("2026-01-01", "2026-07-31")
BLOCK_PHI, RARE, GROWTH_WEEKS, GROWTH_CLAMP = 0.9, 0.01, 8, 1.5


def wk(d: date) -> int:
    return (d - EPOCH).days // 7


def availability(T: date) -> dict:
    counts = pickle.load(open(LAG, "rb"))["counts"]
    wT = wk(T)
    tot, av = {}, {}
    for (c, l, _lid), n in counts.items():
        tot[c] = tot.get(c, 0) + n
        if l <= wT - c:
            av[c] = av.get(c, 0) + n
    return {c: (av.get(c, 0) / tot[c] if tot[c] else 0.0) for c in tot}


def cooccurrence_blocks(seqs, mutations, phi=BLOCK_PHI):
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
    groups: dict = defaultdict(list)
    for i in range(len(mutations)):
        groups[find(i)].append(mutations[i])
    return sorted((sorted(v) for v in groups.values()), key=lambda b: (-len(b), b[0]))


def freqs(sub: pd.DataFrame, muts: list[str], w: np.ndarray | None) -> dict:
    w = np.ones(len(sub)) if w is None else w
    tot = float(w.sum())
    car = {m: 0.0 for m in muts}
    weekly = {m: defaultdict(float) for m in muts}
    wtot = defaultdict(float)
    for si, (week, ms) in enumerate(zip(sub["w"].to_numpy(), sub["muts"].to_numpy())):
        wi = w[si]
        wtot[week] += wi
        for m in ms:
            if m in car:
                car[m] += wi
                weekly[m][week] += wi
    freq = {m: (car[m] / tot if tot else 0.0) for m in muts}
    weekly = {m: {k: (v / wtot[k] if wtot[k] else 0.0) for k, v in weekly[m].items()} for m in muts}
    return {"freq": freq, "weekly": weekly,
            "max_weekly": {m: (max(weekly[m].values()) if weekly[m] else 0.0) for m in muts}}


def slope(weekly: dict, weeks: list[int]) -> float:
    xs, ys = [], []
    for w in weeks[-GROWTH_WEEKS:]:
        f = weekly.get(w)
        if f is None:
            continue
        p = min(max(f, 5e-4), 1 - 5e-4)
        xs.append(w); ys.append(math.log(p / (1 - p)))
    if len(xs) < 2:
        return 0.0
    x = np.array(xs, float); y = np.array(ys, float)
    return float(max(-GROWTH_CLAMP, min(GROWTH_CLAMP, float(np.polyfit(x - x.mean(), y, 1)[0]))))


def main() -> int:
    df = pd.read_csv(TOKENS, sep="\t", dtype=str)
    df["d"] = pd.to_datetime(df["collection_date"]).dt.date
    df["w"] = df["d"].map(wk)
    df["muts"] = df["tokens"].fillna("").map(lambda s: tuple(x for x in s.split(";") if x))
    w1 = df[(df.d >= date.fromisoformat(W1[0])) & (df.d <= date.fromisoformat(W1[1]))].reset_index(drop=True)
    w2 = df[(df.d >= date.fromisoformat(W2[0])) & (df.d <= date.fromisoformat(W2[1]))]
    avail = availability(date.fromisoformat(W1[1]))
    weights = np.array([avail.get(int(w), 0.0) for w in w1["w"].to_numpy()], float)
    muts = sorted({m for ms in w1["muts"] for m in ms})
    f1, f2 = freqs(w1, muts, weights), freqs(w2, muts, None)
    weeks = sorted({int(x) for x in w1["w"]})
    blocks = cooccurrence_blocks(w1["muts"].tolist(), muts)
    block_of = {m: bi for bi, b in enumerate(blocks) for m in b}

    rows = [{"mutation": m, "position": int(m[1:-1]), "wt_aa": m[0], "mut_aa": m[-1],
             "block_id": block_of[m], "freq_w1": f1["freq"][m], "max_weekly_w1": f1["max_weekly"][m],
             "growth": slope(f1["weekly"][m], weeks), "freq_w2": f2["freq"][m],
             "max_weekly_w2": f2["max_weekly"][m],
             "gain": f2["max_weekly"][m] - f1["max_weekly"][m]} for m in muts]
    rare = [r["mutation"] for r in rows if r["freq_w1"] < RARE]
    out = {"design": {"windows": {"W1": list(W1), "W2": list(W2)},
                      "n_sequences": {"W1": int(len(w1)), "W2": int(len(w2))},
                      "n_mutations": len(muts), "n_rare": len(rare),
                      "effective_W1_n": round(float(weights.sum()), 1),
                      "blocks": {"n_blocks": len(blocks), "largest": max((len(b) for b in blocks), default=0)},
                      "labels": "corrected (position space, gaps never collapsed)"},
           "candidates": rows, "rare_cohort": rare}
    (HERE / "corrected_universe.json").write_text(json.dumps(out, indent=1) + "\n")
    pd.DataFrame([{"mutation": r["mutation"], "position": r["position"], "wt_aa": r["wt_aa"],
                   "mut_aa": r["mut_aa"]} for r in rows]).to_csv(HERE / "to_score.tsv", sep="\t", index=False)
    print(json.dumps({"W1": len(w1), "W2": len(w2), "universe": len(muts), "rare": len(rare),
                      "blocks": len(blocks), "effective_n": round(float(weights.sum()), 1),
                      "hits_w2_ge1pct": sum(1 for r in rows if r["freq_w2"] >= 0.01)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
