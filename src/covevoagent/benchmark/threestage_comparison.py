#!/usr/bin/env python
"""G20 — three-stage comparison on the v3 split (raw ESM → DAPT → v3 SFT).

Same dms_v3 position-holdout test set, same metrics as G21: per-assay ×
per-target Spearman for the three stages. No training required:
  - raw_esm_pllr / dapt_pllr columns already in prepared/dms_v3/dms_v3_test.tsv
  - v3 predictions from eval_v3_independent/dms_sft_v3_predictions_test.tsv

Outputs -> benchmark/results/g20_threestage/
"""
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from covevoagent import paths

BENCH = Path(__file__).resolve().parent
OUT = BENCH / "results/g20_threestage"
DMS_TEST = Path((str(paths.data_dir() / "prepared") + '/dms_v3/dms_v3_test.tsv'))
COVEVO_PRED = (paths.output_dir() / "sft_v3/muteffect/eval_checkpoints"
           / "checkpoint-800_predictions_test.tsv")  # formal v3 = checkpoint-800

LOGGER = logging.getLogger("g20")


def setup_logging():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
                        handlers=[logging.FileHandler(OUT / "eval.log"), logging.StreamHandler(sys.stdout)])


def main():
    setup_logging()
    dms = pd.read_csv(DMS_TEST, sep="\t", dtype=str)
    dms["score_raw"] = pd.to_numeric(dms["score_raw"], errors="coerce")
    dms["raw_esm_pllr"] = pd.to_numeric(dms["raw_esm_pllr"], errors="coerce")
    dms["dapt_pllr"] = pd.to_numeric(dms["dapt_pllr"], errors="coerce")
    v3 = pd.read_csv(COVEVO_PRED, sep="\t", dtype=str)
    v3["score_pred"] = pd.to_numeric(v3["score_pred"], errors="coerce")
    v3["score_true"] = pd.to_numeric(v3["score_true"], errors="coerce")
    df = dms.merge(v3[["variant_id", "assay_name", "score_pred", "score_true"]],
                   on=["variant_id", "assay_name"], how="inner")
    LOGGER.info("merged rows: %d (dms %d, v3 %d)", len(df), len(dms), len(v3))

    stages = {
        "raw_esm_pllr": "raw ESM PLLR (zero-shot)",
        "dapt_pllr": "DAPT PLLR (zero-shot)",
        "delta_pllr_dapt_minus_raw": "DAPT−raw PLLR delta",
        "score_pred": "v3 SFT (regression)",
    }
    df["delta_pllr_dapt_minus_raw"] = df["dapt_pllr"] - df["raw_esm_pllr"]

    rows = []
    results = {}
    for assay in sorted(df["assay_name"].unique()):
        g = df[df["assay_name"] == assay]
        results[assay] = {}
        for target in sorted(g["target"].unique()):
            gg = g[g["target"] == target]
            per = {}
            for col, label in stages.items():
                d = gg[["score_raw", col]].dropna()
                if len(d) < 10:
                    continue
                rho, p = spearmanr(d["score_raw"], d[col])
                per[col] = {"n": int(len(d)), "spearman": float(rho), "p": float(p)}
                rows.append({"assay": assay, "target": target, "stage": label,
                             "n": int(len(d)), "spearman": round(float(rho), 4), "p": f"{p:.2e}"})
            results[assay][target] = per
        # pooled per assay
        per_pool = {}
        for col, label in stages.items():
            d = g[["score_raw", col]].dropna()
            if len(d) < 10:
                continue
            rho, p = spearmanr(d["score_raw"], d[col])
            per_pool[col] = {"n": int(len(d)), "spearman": float(rho), "p": float(p)}
            rows.append({"assay": assay, "target": "pooled", "stage": label,
                         "n": int(len(d)), "spearman": round(float(rho), 4), "p": f"{p:.2e}"})
        results[assay]["pooled"] = per_pool
        LOGGER.info("%s pooled: raw=%.3f dapt=%.3f v3=%.3f",
                    assay, per_pool.get("raw_esm_pllr", {}).get("spearman", float("nan")),
                    per_pool.get("dapt_pllr", {}).get("spearman", float("nan")),
                    per_pool.get("score_pred", {}).get("spearman", float("nan")))

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "g20_threestage_table.tsv", sep="\t", index=False)
    report = {"task": "G20 three-stage comparison on v3 split",
              "stages": {"raw_esm_pllr": "zero-shot raw ESM2 PLLR",
                         "dapt_pllr": "zero-shot DAPT PLLR",
                         "score_pred": "v3 DMS SFT regression"},
              "results": results}
    with open(OUT / "g20_threestage_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    # markdown summary
    lines = ["# G20 — Three-Stage Comparison on the v3 Split", "",
             "Same dms_v3 position-holdout test set; Spearman vs labels.", "",
             "| assay | target | raw ESM PLLR | DAPT PLLR | DAPT−raw | v3 SFT |", "|---|---|---|---|---|---|"]
    for assay in sorted(results):
        for target in sorted(results[assay]):
            r = results[assay][target]
            def gv(col):
                return f"{r[col]['spearman']:.3f}" if col in r else "—"
            lines.append(f"| {assay} | {target} | {gv('raw_esm_pllr')} | {gv('dapt_pllr')} | "
                         f"{gv('delta_pllr_dapt_minus_raw')} | {gv('score_pred')} |")
    Path(OUT / "g20_threestage_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    LOGGER.info("report saved")


if __name__ == "__main__":
    main()
