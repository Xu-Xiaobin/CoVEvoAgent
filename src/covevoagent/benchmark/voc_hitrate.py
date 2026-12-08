#!/usr/bin/env python
"""P0-2 — VOC hit-rate (Maher et al. 2022 protocol) for the 2023-2025 VOC era.

Protocol: rank the DMS-covered mutation space (Wuhan background, union of
train/valid/test predictions of the formal v3 ckpt-800) by predicted score;
the hit rate = share of top-k predicted mutations that are RBD-defining
mutations of 2023-2025 VOCs (XBB.1.5/JN.1/KP.3/XEC/LP.8.1/NB.1.8.1/XFG,
from the G23 P1b alignment extraction). Chance baseline = VOC share of the
pool; enrichment = hit-rate / baseline. Also reported for raw-ESM and DAPT
PLLR zero-shot scores (features already in prepared/dms_v3).
"""
import csv
import json
import statistics
from pathlib import Path
from covevoagent import paths

ROOT = paths.repo_root()
EVAL = paths.output_dir() / "dms_sft/dms_sft_v3_muteffect_20260624_1529/eval_v3_independent"
PREP = paths.data_dir() / "prepared/dms_v3"
P1B = paths.output_dir() / "antigenic_cartography_v2/g23_p1b_mutation_vectors.json"
G11 = paths.output_dir() / "fitness_forecast/train_era_mutations.tsv"
OUT = paths.output_dir() / "p0_short_tasks/p0_voc_hitrate.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def load_voc_set():
    d = json.loads(P1B.read_text())
    voc = set()
    per_variant = {}
    for variant, v in d["DAPT"]["variants"].items():
        rbd = {(m["pos"], m["wt"], m["mut"]) for m in v["mutations"] if 331 <= m["pos"] <= 531}
        muts = {f"{wt}{pos}{mut}" for pos, wt, mut in rbd}
        per_variant[variant] = sorted(muts)
        voc |= muts
    return voc, per_variant


def load_pool():
    preds = {}
    for split in ("train", "valid", "test"):
        p = EVAL / f"dms_sft_v3_predictions_{split}.tsv"
        with open(p) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["target"] != "Wuhan_Hu_1":
                    continue
                m = r["mutation"]
                a = r["assay_name"]
                preds.setdefault(m, {})[a] = float(r["score_pred"])
    pllr = {}
    for split in ("train", "valid", "test"):
        p = PREP / f"dms_v3_{split}.tsv"
        with open(p) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["target"] != "Wuhan_Hu_1":
                    continue
                pllr.setdefault(r["mutation"], (float(r["raw_esm_pllr"]), float(r["dapt_pllr"])))
    return preds, pllr


def rank_hits(pool_items, scorer, voc_set):
    """pool_items: list of (mutation, score); scorer gives descending sort."""
    scored = sorted([(m, s) for m, s in pool_items if s is not None], key=lambda x: -x[1])
    n = len(scored)
    n_voc_pool = sum(1 for m, _ in scored if m in voc_set)
    out = {"n_pool": n, "n_voc_in_pool": n_voc_pool,
           "baseline": round(n_voc_pool / n, 4) if n else 0.0}
    for k in (0.01, 0.05, 0.10):
        topn = max(1, int(round(n * k)))
        top = scored[:topn]
        hits = sum(1 for m, _ in top if m in voc_set)
        recall = hits / n_voc_pool if n_voc_pool else 0.0
        hit_rate = hits / topn
        out[f"top{int(k*100)}pct"] = {
            "top_n": topn, "n_hits": hits,
            "hit_rate": round(hit_rate, 4),
            "recall": round(recall, 4),
            "enrichment": round(hit_rate / out["baseline"], 2) if out["baseline"] else None,
        }
    return out


def main():
    voc, per_variant = load_voc_set()
    print("VOC RBD-defining mutations (2023-2025):", len(voc))
    for v, m in per_variant.items():
        print(f"  {v:10s} ({len(m)}): {', '.join(sorted(m))}")

    preds, pllr = load_pool()
    pool = set(preds)
    # prospective subset: VOC mutations NOT observed in the train era (>=3 samples)
    train_observed = set()
    with open(G11) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            train_observed.add(r["mutation"])
    new_voc = voc - train_observed
    legacy_voc = voc & train_observed
    print(f"\nDMS pool (Wuhan, unique mutations with v3 predictions): {len(pool)}")
    print("VOC mutations measured in DMS pool:",
          len(voc & pool), "/", len(voc), "->", sorted(voc & pool))
    print("VOC mutations NOT measured (excluded from pool):", sorted(voc - pool))
    print("\nProspective (train-era-unobserved) VOC subset:", len(new_voc),
          "| in pool:", len(new_voc & pool), "->", sorted(new_voc & pool))
    print("Not measured:", sorted(new_voc - pool))

    # z-score per assay within pool, composite = mean of the three z-scores
    za = {}
    for a in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"):
        vals = [preds[m][a] for m in pool if a in preds[m]]
        mu, sd = statistics.mean(vals), statistics.stdev(vals)
        za[a] = {m: (preds[m][a] - mu) / sd for m in pool if a in preds[m]}
    comp = {}
    for m in pool:
        if all(a in preds[m] for a in za):
            comp[m] = statistics.mean(za[a][m] for a in za)

    results = {"voc_set_size": len(voc), "n_pool": len(pool),
               "n_voc_in_pool": len(voc & pool),
               "n_new_voc": len(new_voc),
               "n_new_voc_in_pool": len(new_voc & pool),
               "new_voc_not_measured": sorted(new_voc - pool),
               "voc_not_measured": sorted(voc - pool),
               "per_variant": per_variant}
    results["v3_composite"] = rank_hits(comp.items(), None, voc)
    results["v3_composite_new_voc"] = rank_hits(comp.items(), None, new_voc)
    for a in za:
        results[f"v3_{a}"] = rank_hits(za[a].items(), None, voc)
    results["raw_esm_pllr"] = rank_hits(
        [(m, pllr.get(m, (None,))[0]) for m in pool], None, voc)
    results["dapt_pllr"] = rank_hits(
        [(m, pllr.get(m, (None, None))[1]) for m in pool], None, voc)
    results["dapt_pllr_new_voc"] = rank_hits(
        [(m, pllr.get(m, (None, None))[1]) for m in pool], None, new_voc)
    results["raw_esm_pllr_new_voc"] = rank_hits(
        [(m, pllr.get(m, (None,))[0]) for m in pool], None, new_voc)

    OUT.write_text(json.dumps(results, indent=1))
    print("\n== hit-rate summary (hit_rate | recall | enrichment) ==")
    for k in results:
        if k.startswith(("v3_", "raw_", "dapt_")):
            r = results[k]
            print(f"{k:24s} top1%: {r['top1pct']['hit_rate']} | {r['top1pct']['recall']} | {r['top1pct']['enrichment']}   "
                  f"top5%: {r['top5pct']['hit_rate']} | {r['top5pct']['recall']} | {r['top5pct']['enrichment']}   "
                  f"top10%: {r['top10pct']['hit_rate']} | {r['top10pct']['recall']} | {r['top10pct']['enrichment']}")
    print("\nwrote ->", OUT)


if __name__ == "__main__":
    main()
