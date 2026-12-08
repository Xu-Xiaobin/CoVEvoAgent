#!/usr/bin/env python
"""P0-1 — Rare-beneficial-mutation recall (E2VD's focal metric) for the formal v3.

Protocol (position-held-out test set, ACE2 binding, Wuhan/BA.1/BA.2 pooled):
  beneficial = binding label >= +1.0 (strong gain-of-binding);
  rare       = mutation not observed in the train era (not in G11's 552
               train-era mutations at >=3 samples);
  recall@k   = share of rare-beneficial mutations whose v3 predicted binding
               ranks within the top-k of the test set.
E2VD claims 13% -> 80% rare-beneficial recall; we report our honest number.
"""
import csv
import json
from pathlib import Path
from covevoagent import paths

ROOT = paths.repo_root()
EVAL = paths.output_dir() / "dms_sft/dms_sft_v3_muteffect_20260624_1529/eval_v3_independent"
PREP = paths.data_dir() / "prepared/dms_v3"
G11 = paths.output_dir() / "fitness_forecast/train_era_mutations.tsv"
OUT = paths.output_dir() / "p0_short_tasks/p0_rare_beneficial_recall.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
BENEFICIAL_THRESHOLD = 1.0


def main():
    train_observed = set()
    with open(G11) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            train_observed.add(r["mutation"])

    # labels from prepared test + predictions from the eval output
    rows = []
    preds = {}
    with open(EVAL / "dms_sft_v3_predictions_test.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            preds[(r["variant_id"], r["assay_name"])] = float(r["score_pred"])
    with open(PREP / "dms_v3_test.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["assay_name"] != "ACE2_binding":
                continue
            key = (r["variant_id"], r["assay_name"])
            if key not in preds:
                continue
            rows.append({
                "variant_id": r["variant_id"], "mutation": r["mutation"],
                "position": int(r["position"]),
                "score_true": float(r["score_raw"]), "score_pred": preds[key],
            })

    n = len(rows)
    rows.sort(key=lambda r: -r["score_pred"])
    ranks = {r["variant_id"]: i + 1 for i, r in enumerate(rows)}

    beneficial = [r for r in rows if r["score_true"] >= BENEFICIAL_THRESHOLD]
    rare_beneficial = [r for r in beneficial if r["mutation"] not in train_observed]
    common_beneficial = [r for r in beneficial if r["mutation"] in train_observed]
    print(f"binding test rows: {n}")
    print(f"beneficial (>=+{BENEFICIAL_THRESHOLD}): {len(beneficial)}")
    print(f"rare-beneficial: {len(rare_beneficial)} | common-beneficial: {len(common_beneficial)}")

    def recall(subset, label):
        out = {"n": len(subset)}
        if not subset:
            return out
        for k in (0.01, 0.05, 0.10):
            topn = max(1, int(round(n * k)))
            hit = sum(1 for r in subset if ranks[r["variant_id"]] <= topn)
            out[f"top{int(k*100)}pct"] = {
                "top_n": topn, "n_hits": hit,
                "recall": round(hit / len(subset), 4),
            }
        return out

    results = {
        "n_test_binding": n, "beneficial_threshold": BENEFICIAL_THRESHOLD,
        "n_beneficial": len(beneficial),
        "rare_beneficial_recall": recall(rare_beneficial, "rare"),
        "common_beneficial_recall": recall(common_beneficial, "common"),
        "rare_beneficial_examples": sorted(
            [(r["mutation"], round(r["score_true"], 2), round(r["score_pred"], 2),
              ranks[r["variant_id"]]) for r in rare_beneficial],
            key=lambda x: x[3]),
        "e2vd_claim_for_reference": "E2VD: rare beneficial recall 13% -> 80% (their data/protocol)",
    }
    OUT.write_text(json.dumps(results, indent=1))
    for lbl, key in (("rare-beneficial", "rare_beneficial_recall"),
                     ("common-beneficial", "common_beneficial_recall")):
        r = results[key]
        parts = []
        for k in ("top1pct", "top5pct", "top10pct"):
            v = r[k]
            parts.append(f"{k} recall={v['recall']} ({v['n_hits']}/{r['n']})")
        print(f"{lbl}: n={r['n']} -> " + " | ".join(parts))
    print("\nrare-beneficial details (mutation, true, pred, rank):")
    for row in results["rare_beneficial_examples"][:20]:
        print("  ", row)
    print("\nwrote ->", OUT)


if __name__ == "__main__":
    main()
