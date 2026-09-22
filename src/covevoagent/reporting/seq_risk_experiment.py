#!/usr/bin/env python
"""Sequence-level risk: can aggregated per-mutation scores flag a NEW sequence?

Stage `count`   stream the 24 GB GISAID protein export once and record, for every
                distinct RBD haplotype, how many times it is seen in each month.
Stage `analyze` for each rolling origin, take the haplotypes that first appear in
                the following three months and are still rare, score them by
                aggregating their mutations' v3 z-scores, and ask whether that
                score anticipates the haplotype's later frequency.

Fate is the haplotype's own future frequency, so the question is literally
"does a high score mean this new sequence will spread?"
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from covevoagent.data_prep.build_spike_datasets import stream_fasta  # noqa: E402
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
FASTA = (str(paths.data_dir()) + '/spikeprot0723/spikeprot0723.fasta')
REF_FASTA = ROOT / "output/surveillance_loop/reference_spike.fasta"
OUT = Path("output/seq_risk")
RBD_START, RBD_END = 319, 541
ORIGINS = ["2021-06", "2021-12", "2022-06", "2022-12"]
MIN_LEN, MAX_LEN = 1250, 1290      # canonical spike protein length window
MAX_RBD_MUT = 40                   # real RBD variants differ from Wuhan at <= ~25 sites
DISCOVERY_MONTHS = 3
FATE_MONTHS = 12
RARE_AT_ORIGIN = 0.01
MIN_COUNT = 2


def months_ending_at(end: str, n: int) -> list[str]:
    """The n months up to and including `end`."""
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


def header_date(header: str) -> str:
    for part in (p.strip() for p in header.replace(">", " ").split("|")):
        if len(part) >= 10 and part[4] == "-" and part[7] == "-" and part[:4].isdigit():
            return part[:10]
    return ""


def load_reference_rbd() -> str:
    seq = []
    for line in REF_FASTA.read_text().split("\n"):
        if line.startswith(">") or not line.strip():
            continue
        seq.append(line.strip())
    full = "".join(seq)
    return full[RBD_START - 1:RBD_END]


def stage_count(cap_months=None):
    """One pass over the export -> {rbd: {month: n}} plus month totals."""
    counts: dict[str, Counter] = defaultdict(Counter)
    totals = Counter()
    t0, n = time.time(), 0
    for header, seq in stream_fasta(FASTA):
        n += 1
        if n % 2_000_000 == 0:
            print(f"  {n/1e6:.1f}M records, {len(counts):,} haplotypes, {time.time()-t0:.0f}s", flush=True)
        date = header_date(header)
        if not date or not (MIN_LEN <= len(seq) <= MAX_LEN):
            # records outside the canonical spike length are partial or
            # frame-shifted; slicing them at 319-541 yields a meaningless region
            continue
        rbd = seq[RBD_START - 1:RBD_END]
        if "X" in rbd or len(rbd) != RBD_END - RBD_START + 1:
            continue
        month = date[:7]
        counts[rbd][month] += 1
        totals[month] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "haplotype_month_counts.pkl", "wb") as fh:
        pickle.dump({"counts": {k: dict(v) for k, v in counts.items()}, "totals": dict(totals)}, fh)
    print(f"counted {len(counts):,} distinct RBD haplotypes over {len(totals)} months in {time.time()-t0:.0f}s")


def auc(scores, labels):
    """Mann-Whitney AUC: can the score separate sequences that spread from those that do not?"""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum(1 for a in pos for b in neg if a > b) + 0.5 * sum(1 for a in pos for b in neg if a == b)
    return wins / (len(pos) * len(neg))


def top_enrichment(scores, labels, frac=0.1):
    """Spread rate in the top-scoring fraction versus the base rate."""
    if not scores:
        return float("nan"), float("nan")
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    k = max(1, int(len(order) * frac))
    top = [labels[i] for i in order[:k]]
    return sum(top) / len(top), sum(labels) / len(labels)


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else float("nan")


def stage_analyze(shuffles=2000):
    from covevoagent.benchmark.voc_hitrate import load_pool
    preds, _ = load_pool()
    assays = ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape")
    stats = {}
    for a in assays:
        vals = [preds[m][a] for m in preds if a in preds[m]]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
        stats[a] = (mu, sd)

    def risk_of(mutation):
        if mutation not in preds:
            return None
        p = preds[mutation]
        zs = [((p[a] - stats[a][0]) / stats[a][1]) for a in assays if a in p and stats[a][1] > 0]
        return sum(zs) / len(zs) if zs else None

    with open(OUT / "haplotype_month_counts.pkl", "rb") as fh:
        blob = pickle.load(fh)
    counts, totals = blob["counts"], blob["totals"]
    ref = load_reference_rbd()
    print(f"loaded {len(counts):,} haplotypes, reference RBD {len(ref)} aa, pool {len(preds):,} mutations")

    # precompute mutation list + score per haplotype
    info = {}
    for seq, months in counts.items():
        muts = [f"{ref[i]}{RBD_START + i}{seq[i]}" for i in range(len(ref)) if seq[i] != ref[i]]
        if len(muts) > MAX_RBD_MUT:
            continue  # sanity: too divergent to be a genuine RBD haplotype
        scores = [s for s in (risk_of(m) for m in muts) if s is not None]
        info[seq] = {
            "first": min(months), "months": months, "n_mut": len(muts),
            "covered": len(scores), "max_z": max(scores) if scores else None,
            "mean_z": (sum(scores) / len(scores)) if scores else None,
        }

    results = {}
    for origin in ORIGINS:
        # candidates: already present but rare in the three months ending at the
        # origin (the sequence-level analogue of the rare cohort used for
        # mutation-level forecasting). Defining them as "first appearing after
        # the origin" silently removes every eventual winner, because a winning
        # variant is already common by the end of any three-month window.
        pre = months_ending_at(origin, DISCOVERY_MONTHS)
        fate = months_between(origin, FATE_MONTHS)
        pre_total = sum(totals.get(m, 0) for m in pre) or 1
        fate_total = sum(totals.get(m, 0) for m in fate) or 1
        rows = []
        for seq, d in info.items():
            seen = sum(d["months"].get(m, 0) for m in pre)
            if seen < MIN_COUNT or d["max_z"] is None or d["covered"] < 2:
                continue
            if seen / pre_total > RARE_AT_ORIGIN:
                continue
            fut = max((d["months"].get(m, 0) for m in fate), default=0)
            # every baseline must be computable at the origin: using the full
            # 81-month history would leak the future into the comparison.
            past = {m: c for m, c in d["months"].items() if m <= origin}
            rows.append({"mean_z_primary": d["mean_z"], "max_z": d["max_z"], "n_mut": d["n_mut"],
                         "covered": d["covered"], "seen": seen,
                         "persist": len(past),
                         "max_freq_past": max((past[m] / (totals.get(m) or 1) for m in past), default=0.0),
                         "growth": (past.get(pre[-1], 0) / (totals.get(pre[-1]) or 1))
                                   - (past.get(pre[0], 0) / (totals.get(pre[0]) or 1)),
                         "fate": fut / fate_total})
        if len(rows) < 20:
            results[origin] = {"n": len(rows), "note": "too few candidates"}
            continue

        def corr(key):
            return spearman([r[key] for r in rows], [r["fate"] for r in rows])

        rng = random.Random(0)
        null_mean = []
        vals_mean = [r["mean_z_primary"] for r in rows]
        fates = [r["fate"] for r in rows]
        for _ in range(shuffles):
            rng.shuffle(vals_mean)
            null_mean.append(spearman(vals_mean, fates))

        def pval(obs, null):
            return sum(1 for v in null if abs(v) >= abs(obs)) / len(null)

        # operational question: are the sequences that actually spread inside the
        # model's shortlist? Recall of the true top-5 spreaders at several k.
        order_model = [i for i in sorted(range(len(rows)), key=lambda i: -rows[i]["mean_z_primary"])]
        order_persist = [i for i in sorted(range(len(rows)), key=lambda i: -rows[i]["max_freq_past"])]
        order_growth = [i for i in sorted(range(len(rows)), key=lambda i: -rows[i]["growth"])]
        truth = {i for i in sorted(range(len(rows)), key=lambda i: -rows[i]["fate"])[:5]}
        recall = {f"top{k}": round(len(truth & set(order_model[:k])) / len(truth), 3) for k in (5, 10, 20)}
        recall_base = {f"top{k}": round(len(truth & set(order_persist[:k])) / len(truth), 3) for k in (5, 10, 20)}
        recall_growth = {f"top{k}": round(len(truth & set(order_growth[:k])) / len(truth), 3) for k in (5, 10, 20)}
        r_mean_primary = corr("mean_z_primary")
        results[origin] = {
            "n": len(rows), "pre_window": f"{pre[0]}..{pre[-1]}", "fate_window": f"{fate[0]}..{fate[-1]}",
            "mean_coverage": round(sum(r["covered"] / r["n_mut"] for r in rows) / len(rows), 3),
            "spearman_mean_z": round(r_mean_primary, 4),
            "p_mean_z": round(pval(r_mean_primary, null_mean), 4),
            "spearman_max_z_secondary": round(corr("max_z"), 4),
            "spearman_nmuts_note": "max_z over a haplotype inflates with mutation count; "
                                    "mean_z is therefore the primary aggregation",
            "baseline_spearman": {
                "months_already_seen": round(corr("persist"), 4),
                "peak_frequency_so_far": round(corr("max_freq_past"), 4),
                "recent_growth": round(corr("growth"), 4),
                "n_mutations": round(corr("n_mut"), 4),
            },
            "recall_of_true_top5_model": recall,
            "recall_of_true_top5_baselines": {"peak_freq_so_far": recall_base, "recent_growth": recall_growth},
            "top_fate_examples": sorted(
                [{"mean_z": round(r["mean_z_primary"], 3), "max_z": round(r["max_z"], 3),
                  "fate": round(r["fate"], 6), "n_mut": r["n_mut"], "seen": r["seen"]}
                 for r in rows], key=lambda x: -x["fate"])[:5],
        }
        print(f"  {origin}: n={len(rows)} cov={results[origin]['mean_coverage']:.2f} | "
              f"rho(mean_z)={r_mean_primary:.3f} p={results[origin]['p_mean_z']:.3f} | "
              f"| baselines: peak_freq={results[origin]['baseline_spearman']['peak_frequency_so_far']:.3f} "
              f"growth={results[origin]['baseline_spearman']['recent_growth']:.3f} | "
              f"recall@10 model={recall['top10']} vs peak_freq={recall_base['top10']} growth={recall_growth['top10']}")

    (OUT / "seq_risk_report.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"written -> {OUT/'seq_risk_report.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["count", "analyze"])
    ap.add_argument("--shuffles", type=int, default=2000)
    a = ap.parse_args()
    if a.stage == "count":
        stage_count()
    else:
        stage_analyze(a.shuffles)
