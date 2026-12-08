#!/usr/bin/env python
"""G29 pass 1 - submission-date-aware availability table from the GISAID metadata.

Builds, in ONE streaming pass over esm_ft/data/metadata.tsv (18.5M rows, 4.0 GB), the joint
distribution needed to reconstruct "what did a real-time system actually have?" at any date:

    counts[(collection_week, lag_weeks, lineage)] = n_sequences
    lag_weeks = max(0, submission_week - collection_week), capped at LAG_CAP

A sequence collected in week c is available at analysis date T iff c + lag <= T, so this single
table answers every availability question without a second pass and without holding 18.5M rows.

Also records the submission-lag distribution (the feasibility check required by report 17.5-P-C:
if the median lag were >= the forecast horizon, the whole exercise would be unidentifiable).

Output: availability_counts.pkl (dict + metadata), lag_stats.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
from covevoagent import paths

HERE = Path(__file__).resolve().parent
META = paths.data_dir() / "metadata.tsv"
USECOLS = ["Lineage", "Sample Collection Date", "Submission Date"]
LAG_CAP = 260          # weeks (~5 years); longer lags are folded into the cap
CHUNK = 2_000_000
WEEK = 7 * 86400


def to_epoch(s: pd.Series) -> pd.Series:
    """Parse YYYY-MM-DD / YYYY-MM / YYYY to epoch seconds (NaN where unparseable)."""
    out = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    miss = out.isna()
    if miss.any():
        out2 = pd.to_datetime(s[miss], format="%Y-%m", errors="coerce")
        out.loc[miss] = out2
        miss = out.isna()
    if miss.any():
        out3 = pd.to_datetime(s[miss], format="%Y", errors="coerce")
        out.loc[miss] = out3
    return out


def main() -> int:
    t0 = time.time()
    counts: Counter = Counter()
    lineage_id: dict[str, int] = {}
    total = 0
    bad_col = bad_sub = 0
    lag_hist = Counter()

    reader = pd.read_csv(META, sep="\t", usecols=USECOLS, dtype=str,
                         chunksize=CHUNK, quoting=3, engine="c", on_bad_lines="skip")
    for ci, chunk in enumerate(reader, 1):
        total += len(chunk)
        col = to_epoch(chunk["Sample Collection Date"])
        sub = to_epoch(chunk["Submission Date"])
        bad_col += int(col.isna().sum())
        bad_sub += int(sub.isna().sum())
        ok = col.notna() & sub.notna()
        col, sub = col[ok], sub[ok]
        lin = chunk["Lineage"].fillna("Unknown")[ok]

        cw = (col.astype("int64") // (WEEK * 10**9)).to_numpy()
        sw = (sub.astype("int64") // (WEEK * 10**9)).to_numpy()
        lag = sw - cw
        lag[lag < 0] = 0
        lag[lag > LAG_CAP] = LAG_CAP
        for name in pd.unique(lin):
            lineage_id.setdefault(name, len(lineage_id))
        lid = lin.map(lineage_id).to_numpy()

        df = pd.DataFrame({"cw": cw, "lag": lag, "lid": lid})
        g = df.groupby(["cw", "lag", "lid"], sort=False).size()
        for (a, b, c), v in g.items():
            counts[(int(a), int(b), int(c))] += int(v)
        lag_hist.update(Counter(lag.tolist()))
        print(f"  chunk {ci}: rows={len(chunk):,} cum={total:,} keys={len(counts):,} "
              f"({time.time()-t0:.0f}s)", flush=True)

    with open(HERE / "availability_counts.pkl", "wb") as fh:
        pickle.dump({"counts": dict(counts), "lineage_id": lineage_id,
                     "lag_cap": LAG_CAP}, fh, protocol=4)

    tot_lag = sum(lag_hist.values())
    import numpy as np
    vals = np.repeat(np.array(sorted(lag_hist)), [lag_hist[k] for k in sorted(lag_hist)])
    q = {f"p{p}": float(np.percentile(vals, p)) for p in (5, 25, 50, 75, 90, 95, 99)}
    stats = {
        "rows_total": total, "rows_unparseable_collection": bad_col,
        "rows_unparseable_submission": bad_sub,
        "rows_used": int(tot_lag), "n_lineages": len(lineage_id),
        "n_keys": len(counts),
        "lag_weeks_quantiles": q,
        "share_available_by_lag": {str(k): round(lag_hist[k] / tot_lag, 6) for k in (0, 1, 2, 4, 8, 13, 26, 52)},
        "share_lag_gt_13w": round(sum(v for k, v in lag_hist.items() if k > 13) / tot_lag, 6),
        "share_lag_gt_26w": round(sum(v for k, v in lag_hist.items() if k > 26) / tot_lag, 6),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (HERE / "lag_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
