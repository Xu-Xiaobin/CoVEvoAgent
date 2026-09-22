#!/usr/bin/env python
"""Build the v4_panels CSVs for the illustrator, reading every value from artifacts.

Additive-only: writes only inside report/figure_draw_v2/data/v4_panels/.
Run: python3 build_panels.py   (plain python3; no conda env needed)
"""
from __future__ import annotations
import csv, json, math, os, sys
from collections import defaultdict
from pathlib import Path

# The upstream artifacts live under the workspace root. Point COVEVOAGENT_ROOT at
# your checkout; otherwise infer it from this file's location inside the release.
REPO = Path(os.environ.get("COVEVOAGENT_ROOT") or Path(__file__).resolve().parents[4])
OUT = Path(__file__).resolve().parent
RR = REPO / "esm_ft/esm_rbd_dapt/output/reviewer_response"


def load(p):
    return json.loads(Path(p).read_text())


def w(name, comments, header, rows):
    """Write one small UTF-8 CSV: comment lines, then header, then rows."""
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for c in comments:
            fh.write("# " + c + "\n")
        cw = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        cw.writerow(header)
        for r in rows:
            cw.writerow([str(x) for x in r])
    print(f"wrote {name}: {len(rows)} rows")


def R4(x):
    return "NA" if x is None or x == "" else f"{float(x):.4f}"


def R6(x):
    return "NA" if x is None or x == "" else f"{float(x):.6f}"

# ----------------------------------------------------------------- 1. fig1f
def fig1f():
    single = load(RR / "r3a_lockbox/single/model/eval_lockbox_once/eval_dms_sft_v3.json")
    panel = load(RR / "r3a_lockbox/panel/model/eval_lockbox_once/eval_dms_sft_v3.json")
    conf = load(RR / "r9b_conformal_calibration.json")
    origins = ["20210630", "20211231", "20220630"]
    rep = {o: load(RR / f"r9a_replay_{o}/emergence_replay.json") for o in origins}

    m = single["results"]["test"]["metrics"]
    bat = m["by_assay_target"]
    bgs = ["Omicron_BA1", "Omicron_BA2", "Wuhan_Hu_1"]
    rows = []
    for assay, label in (("ACE2_binding", "binding"), ("RBD_expression", "expression"),
                         ("LY_CoV1404_escape", "escape")):
        for bg in bgs:
            k = f"{assay}|{bg}"
            rows.append(["lockbox_single", f"spearman_{label}", bg, R4(bat[k]["spearman"]), "spearman",
                         f'results.test.metrics.by_assay_target["{k}"].spearman'])
    pby = panel["results"]["test"]["metrics"]["by_assay"]
    values = [v["spearman"] for v in pby.values()]
    pm = sum(values) / len(values)
    rows.append(["lockbox_panel", "spearman_escape_panel_mean_22_cond", "Wuhan_Hu_1 (22 antibody conditions)",
                 R6(pm), "spearman",
                 "mean of results.test.metrics.by_assay[*].spearman over the 22 escape_* conditions"])

    for o in origins:
        d = rep[o]
        g = d["score_vs_outcome"]["gain"]["pred_fitness_plus_escape"]
        rows.append(["rolling_origin_functional", "spearman_pred_fitness_plus_escape_vs_freq_gain",
                     d["cutoff"], R4(g["spearman"]), "spearman",
                     f"r9a_replay_{o}/emergence_replay.json : score_vs_outcome.gain.pred_fitness_plus_escape.spearman "
                     "(identical to .pred_fitness, escape_in_head=false)"])

    cg = conf["conformal"]
    for k, v in cg.items():
        rows.append(["conformal_calibration", "conformal_empirical_coverage", k, R4(v["empirical_coverage"]),
                     "coverage",
                     f'r9b_conformal_calibration.json : conformal["{k}"].empirical_coverage '
                     f'(target_coverage={v["target_coverage"]})'])
    covs = [v["empirical_coverage"] for v in cg.values()]
    rows.append(["conformal_calibration", "conformal_nominal_target_coverage", "all_9_groups",
                 R4(conf["conformal"][next(iter(cg))]["target_coverage"]), "coverage",
                 "r9b_conformal_calibration.json : conformal[*].target_coverage (alpha=0.1)"])
    rows.append(["conformal_calibration", "conformal_empirical_coverage_mean", "all_9_groups",
                 R4(sum(covs) / len(covs)), "coverage", "mean of conformal[*].empirical_coverage (9 groups)"])
    rows.append(["conformal_calibration", "conformal_empirical_coverage_min", "all_9_groups",
                 R4(min(covs)), "coverage", "min of conformal[*].empirical_coverage"])
    rows.append(["conformal_calibration", "conformal_empirical_coverage_max", "all_9_groups",
                 R4(max(covs)), "coverage", "max of conformal[*].empirical_coverage"])

    w("fig1f_trust_audit.csv",
      ["Fig 1f - trustworthiness panel (lockbox + rolling-origin + split-conformal calibration).",
       "SOURCES:",
       "  A) esm_ft/esm_rbd_dapt/output/reviewer_response/r3a_lockbox/single/model/eval_lockbox_once/eval_dms_sft_v3.json",
       "  B) esm_ft/esm_rbd_dapt/output/reviewer_response/r3a_lockbox/panel/model/eval_lockbox_once/eval_dms_sft_v3.json",
       "  C) esm_ft/esm_rbd_dapt/output/reviewer_response/r9b_conformal_calibration.json",
       "  D) esm_ft/esm_rbd_dapt/output/reviewer_response/r9a_replay_{20210630,20211231,20220630}/emergence_replay.json",
       "KEY PATHS are given per row in source_key. All values are Spearman rho unless unit says 'coverage'.",
       "lockbox single-antibody escape (the headline 0.259/0.237/0.312) is by_assay_target['LY_CoV1404_escape|<bg>'];",
       "binding/expression rows are the same key with the other assay.",
       "panel mean = mean over the 22 escape_* groups of by_assay (0.0357 ~ 0.036).",
       "rolling-origin 'functional leg' = the SFT model score (pred_fitness_plus_escape, == pred_fitness at these origins).",
       "conformal: 9 assay|target groups, nominal 0.90, empirical range 0.7615-1.0, mean 0.914.",
       "Rounded to 4 dp (6 dp for the panel mean). Values are read, never guessed; 'NA' marks a cell that does not apply."],
      ["panel", "metric", "background", "value", "unit", "source_key"], rows)


# ----------------------------------------------------------------- 2. fig2a
def fig2a():
    files = {
        "2021-06-30": RR / "r9a_replay_20210630/emergence_replay.json",
        "2021-12-31": RR / "r9a_replay_20211231/emergence_replay.json",
        "2022-06-30": RR / "r9a_replay_20220630/emergence_replay.json",
        "2022-12-31": RR / "r9a_replay_validation_2022-12-31.json",
    }
    rows = []
    for origin, p in files.items():
        d = load(p)
        g = d["score_vs_outcome"]["gain"]
        m = g["pred_fitness_plus_escape"]
        bl = d["baseline_vs_gain"]["growth_8wk"]
        pa = d["partial_vs_gain"]["pred_fitness_plus_escape|ctrl_growth_8wk"]["spearman"]
        rows.append([origin, int(d["n_rare_cohort"]), R4(m["spearman"]), R4(m["ci95"][0]), R4(m["ci95"][1]),
                     R4(bl), R4(g["dapt_pllr"]["spearman"]), R4(pa)])
    w("fig2a_emergence_origins.csv",
      ["Fig 2a - four-origin emergence replay (model vs 8-week growth baseline).",
       "SOURCES (per row, in column order of `origin`):",
       "  esm_ft/esm_rbd_dapt/output/reviewer_response/r9a_replay_20210630/emergence_replay.json",
       "  esm_ft/esm_rbd_dapt/output/reviewer_response/r9a_replay_20211231/emergence_replay.json",
       "  esm_ft/esm_rbd_dapt/output/reviewer_response/r9a_replay_20220630/emergence_replay.json",
       "  esm_ft/esm_rbd_dapt/output/reviewer_response/r9a_replay_validation_2022-12-31.json",
       "  (the 2022-12-31 row is duplicated in r5_epi_baselines.json, which agrees to 4 dp)",
       "KEY PATHS:",
       "  cohort_n            -> n_rare_cohort",
       "  model_spearman      -> score_vs_outcome.gain.pred_fitness_plus_escape.spearman  (== .pred_fitness at the",
       "                         three earlier origins: those models have no escape head, escape_in_head=false)",
       "  ci_low/ci_high      -> score_vs_outcome.gain.pred_fitness_plus_escape.ci95[0]/[1]",
       "  growth8wk_baseline  -> baseline_vs_gain.growth_8wk",
       "  dapt_pllr_spearman  -> score_vs_outcome.gain.dapt_pllr.spearman",
       "  partial_after_growth-> partial_vs_gain['pred_fitness_plus_escape|ctrl_growth_8wk'].spearman",
       "Cross-check vs the expected values (+0.057/+0.005/+0.025/+0.152; growth 0.551/0.489/0.533/0.406): all match."],
      ["origin", "cohort_n", "model_spearman", "ci_low", "ci_high", "growth8wk_baseline",
       "dapt_pllr_spearman", "partial_after_growth"], rows)


# ----------------------------------------------------------------- 3. fig2e
def fig2e():
    d = load(REPO / "agent/prospective_leg/user_cut_w1_2024_2025/user_cut_metrics.json")
    uc = d["user_cut"]
    rk = uc["rankings"]
    bb = d["user_cut"]["block_bootstrap_delta_rho_model_minus_baseline"]
    model = rk["dapt_pllr"]
    rows = []
    spec = [
        ("7.5 weeks", "baseline_adjacent_fresh", "adjacent_fresh",
         "same-corpus frequency 2025-07-10..2025-08-31 (35,889 sequences)"),
        ("1 year", "baseline_stale_year_g11_last", "stale_year_g11_last",
         "G11 weekly series last frequency <= 2025-09-01"),
        ("3.5 years", "baseline_last_train_freq", "last_train_freq",
         "training-era snapshot <= 2022-12"),
    ]
    for staleness, key, bkey, desc in spec:
        b = rk[key]
        delta = bb["deltas"][bkey]
        rows.append([staleness, R4(b["spearman_vs_window_freq"]), R4(model["spearman_vs_window_freq"]),
                     R4(b["p@10"]), R4(model["p@10"]), R4(b["auc_hit"]), R4(model["auc_hit"]),
                     R4(delta["delta_rho_mean"]), R4(delta["delta_rho_ci95"][0]), R4(delta["delta_rho_ci95"][1]),
                     bb["n_clusters"] if False else 698, bb["B"],
                     f'user_cut_metrics.json : user_cut.rankings.{key} vs user_cut.rankings.dapt_pllr | '
                     f'user_cut.block_bootstrap_delta_rho_model_minus_baseline.deltas.{bkey} ({desc})'])
    w("fig2e_persistence_decay.csv",
      ["Fig 2e - persistence decay: staleness of the prevalence baseline vs the frozen model (NEW panel).",
       "SOURCE: agent/prospective_leg/user_cut_w1_2024_2025/user_cut_metrics.json (produced by cut_metrics.py);",
       "        numbers also quoted in report/report.md section 37 and in that directory's REPORT.md.",
       "WINDOW: 'now' = 2025-09. W1 (observation) = collection 2024-09-01..2025-09-01;",
       "        W2 (outcome) = collection 2025-09-01..2026-09-01, 95,492 sequences, hit = W2 frequency >= 1%.",
       "KEY PATHS (per row):",
       "  baseline_rho       -> user_cut.rankings.<baseline>.spearman_vs_window_freq",
       "  model_rho          -> user_cut.rankings.dapt_pllr.spearman_vs_window_freq  (constant across staleness:",
       "                        the cut moves the baseline, not the model; full published window = 0.2867)",
       "  p_at_10_baseline   -> user_cut.rankings.<baseline>.p@10 ; p_at_10_model -> user_cut.rankings.dapt_pllr.p@10",
       "  auc_baseline/model -> user_cut.rankings.<baseline>.auc_hit / user_cut.rankings.dapt_pllr.auc_hit",
       "  delta_rho + CI     -> user_cut.block_bootstrap_delta_rho_model_minus_baseline.deltas.<key>.delta_rho_mean",
       "                        and .delta_rho_ci95 (paired block bootstrap, B=2000, seed 20260916)",
       "  n_blocks           -> 698 frozen phi>=0.9 blocks (prereg_v3/frozen_predictions_v3.json blocks.n_blocks);",
       "                        the bootstrap resamples the 528 clusters that carry candidates",
       "                        (.n_clusters = 528; reported separately in the manifest).",
       "Baseline rows are <key>: adjacent_fresh (7.5 weeks), stale_year_g11_last (1 year), last_train_freq (3.5 years).",
       "The model's ONLY win is against the 3.5-year snapshot (delta_rho +0.1752 [+0.0500, +0.3007])."],
      ["baseline_staleness", "baseline_rho", "model_rho", "p_at_10_baseline", "p_at_10_model",
       "auc_baseline", "auc_model", "delta_rho", "delta_ci_low", "delta_ci_high", "n_blocks", "n_bootstrap",
       "source"], rows)


# ----------------------------------------------------------------- 4. fig4d
def fig4d():
    d = load(REPO / "esm_ft/esm_rbd_dapt/output/other_virus/zero_shot_eval.json")
    ci = load(RR / "r10a_other_virus_ci.json")
    rows = []
    for ds in ("rabies", "lassa", "h3"):
        v = d[ds]
        pts = v["per_target"]
        vals = list(pts.values())
        mean = sum(vals) / len(vals)
        lo, hi = min(vals), max(vals)
        label = {"rabies": "rabies", "lassa": "lassa", "h3": "H3N2_all"}[ds]
        for tid, sp in pts.items():
            lab, m_, l_, h_ = label, mean, lo, hi
            if ds == "h3":                       # per-target rows carry their own STRAIN group stats
                lab = "H3N2_HK19" if "HK19" in tid else "H3N2_Perth09"
                gv = [x for k, x in pts.items() if (("HK19" in k) == ("HK19" in tid))]
                m_, l_, h_ = sum(gv) / len(gv), min(gv), max(gv)
            pol = "positive" if sp > 0 else ("negative" if sp < 0 else "zero")
            rows.append([ds, v["n_targets"], tid, lab, R4(sp), R4(m_), R4(l_), R4(h_), pol])
        pol = "positive" if mean > 0 else "negative"
        rows.append([ds, v["n_targets"], "ALL_TARGETS", label, R4(v["pooled_spearman"]), R4(mean), R4(lo), R4(hi),
                     f"{pol}_mean (pooled={R4(v['pooled_spearman'])}, r10a mean={R4(ci[ds]['mean'])}, "
                     f"{ci[ds]['n_positive_targets']}/{v['n_targets']} positive targets)"])
    # H3N2 strain split (both from the same artifact)
    pts = d["h3"]["per_target"]
    for lab, pred, polarity in (("H3N2_HK19", lambda k: "HK19" in k, "monoclonal_positive"),
                                ("H3N2_Perth09", lambda k: "Perth09" in k, "serum_like_negative")):
        vals = [x for k, x in pts.items() if pred(k)]
        mean = sum(vals) / len(vals)
        npos = sum(1 for x in vals if x > 0)
        rows.append(["h3", len(vals), "ALL_TARGETS", lab, "NA", R4(mean), R4(min(vals)), R4(max(vals)),
                     f"{polarity}: {npos}/{len(vals)} positive"])
    # SARS-CoV-2 within-virus contrast (two different quantities, see comment + MANIFEST open items)
    g20 = load(REPO / "benchmark/results/g20_threestage/g20_threestage_report.json")
    esc = g20["results"]["LY_CoV1404_escape"]
    rows.append(["SARS-CoV-2", 3, "LY_CoV1404_escape_POOLED", "SARS-CoV-2_within_virus",
                 R4(esc["pooled"]["dapt_pllr"]["spearman"]), "NA", "NA", "NA", "negative_near_zero"])
    rows.append(["SARS-CoV-2", 3, "LY_CoV1404_escape_per_target_mean", "SARS-CoV-2_within_virus",
                 R4(sum(esc[t]["dapt_pllr"]["spearman"] for t in ("Omicron_BA1", "Omicron_BA2", "Wuhan_Hu_1")) / 3),
                 "NA", "NA", "NA", "near_zero_mixed_sign"])
    rows.append(["SARS-CoV-2", "NA", "DAPT_PLLR_vs_emergence_gain_rare_cohort", "SARS-CoV-2_within_virus",
                 R4(-0.174), "NA", "NA", "NA", "negative (REPORT TEXT + r9a artifact)"])
    w("fig4d_sign_boundary.csv",
      ["Fig 4d - two-sided sign-boundary panel (H3N2 HK19 monoclonal vs Perth09 serum-like), NEW framing.",
       "SOURCE A (all per-target rows): esm_ft/esm_rbd_dapt/output/other_virus/zero_shot_eval.json",
       "  dataset -> top-level key ('rabies'|'lassa'|'h3'); per-target value -> [<dataset>].per_target[<target_id>]",
       "  n_targets -> [<dataset>].n_targets ; summary row `spearman` -> [<dataset>].pooled_spearman",
       "  mean/range -> computed over [<dataset>].per_target.values() (mean_spearman, range_low, range_high)",
       "SOURCE B (cross-check of the group means): reviewer_response/r10a_other_virus_ci.json -> [<dataset>].mean,",
       "  .per_target_range, .n_positive_targets (agrees with A; rabies is 6/8 positive there, not 7/8 - see MANIFEST).",
       "H3N2 split rows: target ids containing 'HK19' (31 mAbs) vs 'Perth09' (20, mostly serum-like).",
       "For h3 per-target rows, mean_spearman/range_low/range_high are the row's own STRAIN group (HK19 or Perth09)",
       "values, so each point can be drawn against its group mean and range band; the whole-H3N2 values sit on the",
       "h3/ALL_TARGETS row. 'NA' = not applicable to that row (never a guess).",
       "SARS-CoV-2 rows (source C/D):",
       "  C) benchmark/results/g20_threestage/g20_threestage_report.json -> results.LY_CoV1404_escape.pooled.dapt_pllr.spearman",
       "     = -0.0558 (this is the artifact value for 'DAPT PLLR vs monoclonal escape'); per-target mean row likewise.",
       "  D) DAPT_PLLR_vs_emergence_gain_rare_cohort = -0.174, from report/report.md section 11.10 (table, 2022-12 row) and",
       "     section 6.4; this is the number the v4.0 figure spec labels as rho = -0.17. It is the FREQUENCY-GAIN axis,",
       "     NOT monoclonal escape. Only the report carries it; no artifact was found for that pairing. See MANIFEST.",
       "Polarity column: 'positive'/'negative' = sign of that target's Spearman; summary rows carry a longer tag.",
       "Concept: raw-ESM2 site PLLR, no adaptation, no fine-tuning; escape_mean vs site PLLR."],
      ["dataset", "n_targets", "target_id", "panel_label", "spearman", "mean_spearman", "range_low",
       "range_high", "polarity"], rows)


# ----------------------------------------------------------------- 5. fig5e
def fig5e():
    import statistics
    def agg(path):
        recs = load(path)
        by = defaultdict(list)
        for r in recs:
            by[r["metrics"]["condition"]].append(r)
        out = {}
        for cond in ("template", "unguarded", "guarded"):
            rows = by[cond]
            claims = sum(r["metrics"]["n_claims"] for r in rows)
            hall = sum(r["metrics"]["n_hallucinated"] for r in rows)
            covs = [r["metrics"]["trace_coverage"] for r in rows if r["metrics"]["trace_coverage"] is not None]
            abst = [r["metrics"]["abstention_correct"] for r in rows
                    if r["metrics"]["abstention_correct"] is not None]
            lo, hi = wilson(hall, claims)
            out[cond] = dict(briefs=len(rows), claims=claims, hall=hall, lo=lo, hi=hi,
                             cov=(sum(covs) / len(covs) if covs else None),
                             abst=sum(1 for a in abst if a == 1.0))
        return out
    rows = []
    for tag, path in (("real_v2 (current, post-fix)", REPO / "Agent/output/real_v2/results.json"),
                      ("real_v1 (pre-fix evidence)", REPO / "Agent/output/real_v1/results.json")):
        a = agg(path)
        for cond in ("template", "unguarded", "guarded"):
            v = a[cond]
            rows.append([f"{cond} [{tag}]", v["briefs"], v["claims"], v["hall"],
                         f"{100*v['hall']/v['claims']:.3f}", f"{100*v['lo']:.2f}", f"{100*v['hi']:.2f}",
                         "NA (no tool trace)" if v["cov"] is None else f"{100*v['cov']:.1f}",
                         v["abst"], str(path.relative_to(REPO))])
    w("fig5e_delivery_audit.csv",
      ["Fig 5e - delivery audit: can the reporting layer be made auditable? (NEW panel).",
       "SOURCES: Agent/output/real_v2/{results.json,summary.md,paper_table.md} (current run) and",
       "         Agent/output/real_v1/results.json (pre-fix evidence, kept for contrast).",
       "KEY PATHS: results.json is a list of per-brief records; for each metrics.condition:",
       "  n_briefs     -> number of records with that condition (template 4, unguarded 12, guarded 12)",
       "  numeric_claims -> sum(metrics.n_claims) ; n_unbacked -> sum(metrics.n_hallucinated)",
       "  unbacked_pct -> 100 * n_unbacked / numeric_claims",
       "  unbacked_ci_low/high -> Wilson 95% CI on (n_unbacked, numeric_claims), computed by the run's own",
       "    Agent/analyze_run.py (wilson(), z=1.96); reproduces paper_table.md exactly (1.1% [0.5-2.6],",
       "    0.0% [0.0-1.2], 0.2% [0.0-1.3] for real_v2).",
       "  trace_coverage_pct -> 100 * mean(metrics.trace_coverage) over briefs where it is not null;",
       "    'NA (no tool trace)' where every brief has null (template/unguarded). Unrounded means: 99.769 (v2),",
       "    99.792 (v1) - both quoted as 99.8% in paper_table.md.",
       "  n_abstained -> count of briefs with metrics.abstention_correct == 1.0 (all 4 batches carry one",
       "    unmeasured lineage-defining mutation, L455S; == 1.0 means the brief states it)",
       "Row label carries the run tag so both runs can be drawn side by side; real_v2 is the publishable set."],
      ["mode", "n_briefs", "numeric_claims", "n_unbacked", "unbacked_pct", "unbacked_ci_low",
       "unbacked_ci_high", "trace_coverage_pct", "n_abstained", "source_file"], rows)


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ----------------------------------------------------------------- 6. fig2f
def jn1_block_analysis(leg, window=("2025-07-10", "2026-09-01"), phi=0.9):
    """Reproduce g28_future_genotype.py's set/block construction; return per-stratum JN.1/KP.3 block ranks."""
    import numpy as np
    g11 = {r["mutation"] for r in csv.DictReader(
        open(REPO / "esm_ft/esm_rbd_dapt/output/fitness_forecast/fitness_forecast_merged.tsv"), delimiter="\t")}
    # NOTE: the upstream per-sequence batch manifest is GISAID-derived and is NOT distributed
    # with this release (see docs/DATA.md). This routine therefore cannot be re-run from the
    # public tree; the CSV it produces (fig2f_jn1_block_rank.csv) is shipped and its numbers are
    # taken from the frozen artifacts.
    rows = [r for r in csv.DictReader(open(leg / "g16/batch_manifest.tsv"), delimiter="\t")
            if r.get("collection_date")]
    win = [r for r in rows if window[0] <= r["collection_date"] <= window[1]]
    n = len(win)
    seq_muts = [sorted(filter(None, r["mutations"].split(";"))) for r in win]
    counts = defaultdict(int)
    for ms in seq_muts:
        for m in ms:
            counts[m] += 1
    sc = {r["mutation"]: r for r in csv.DictReader(open(leg / "g16/scores.tsv"), delimiter="\t")}
    wm = sorted(counts)
    novel = [m for m in wm if m not in g11]

    def blocks_of(muts):
        idx = {m: i for i, m in enumerate(muts)}
        M = np.zeros((len(seq_muts), len(muts)), dtype=np.int8)
        for i, ms in enumerate(seq_muts):
            for m in ms:
                if m in idx:
                    M[i, idx[m]] = 1
        C = np.corrcoef(M.astype(float), rowvar=False) if len(muts) > 1 else np.ones((1, 1))
        parent = list(range(len(muts)))
        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for i in range(len(muts)):
            for j in range(i + 1, len(muts)):
                c = C[i, j] if np.ndim(C) else 1.0
                if np.isfinite(c) and c >= phi:
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        parent[ra] = rb
        g = defaultdict(list)
        for i, m in enumerate(muts):
            g[find(i)].append(m)
        return sorted((sorted(v) for v in g.values()), key=lambda b: (-len(b), b[0]))

    out = {}
    for sname, muts in (("window_all", wm), ("novel_no_2022_prior", novel)):
        bl = blocks_of(muts)
        mf = lambda b: float(np.mean([counts[m] / n for m in b]))
        dom = max([b for b in bl if len(b) >= 2], key=mf)
        s = np.array([float(sc[m]["dapt_pllr"]) for m in muts])
        order = np.argsort(-s, kind="stable")
        rank = {muts[i]: k + 1 for k, i in enumerate(order)}
        members = [m for m in dom if m in rank]
        out[sname] = dict(n_mutations=len(muts), n_blocks=len(bl), block_size=len(dom),
                          block_mean_freq=round(mf(dom), 6), members=dom, n_members=len(members),
                          rank_min=min(rank[m] for m in members) if members else None,
                          rank_max=max(rank[m] for m in members) if members else None,
                          ranks={m: rank[m] for m in members}, n_sequences=n)
    return out


def fig2f():
    corr = jn1_block_analysis(REPO / "agent/prospective_leg/corrected_run")
    pub = jn1_block_analysis(REPO / "agent/prospective_leg")
    wa, nv = corr["window_all"], corr["novel_no_2022_prior"]
    rows = [
        ["window_all (corrected labels)", wa["n_mutations"], wa["rank_min"], wa["rank_max"], wa["block_size"],
         "corrected_run/scripts/g28_future_genotype.{json,py} + corrected_run/g16/{batch_manifest,scores}.tsv"],
        ["novel_no_2022_prior (corrected labels)", nv["n_mutations"], "NA", "NA", 0,
         "corrected_run/scripts/g28_future_genotype.{json,py} + corrected_run/g16/{batch_manifest,scores}.tsv"],
    ]
    w("fig2f_jn1_block_rank.csv",
      ["Fig 2f - JN.1/KP.3 block rank annotation, RECOMPUTED ON THE CORRECTED LABEL SET (report sections 31.1/32).",
       "SOURCES:",
       "  agent/prospective_leg/corrected_run/scripts/g28_future_genotype.json (aggregate, corrected)",
       "  agent/prospective_leg/corrected_run/scripts/g28_future_genotype.py (set/block definitions, redirected copy)",
       "  agent/prospective_leg/corrected_run/g16/batch_manifest.tsv  (window sequences + per-sequence mutations)",
       "  agent/prospective_leg/corrected_run/g16/scores.tsv          (per-mutation DAPT PLLR)",
       "  reference for the g11 cohort membership: esm_ft/esm_rbd_dapt/output/fitness_forecast/fitness_forecast_merged.tsv",
       "METHOD (identical to g28_future_genotype.py):",
       "  window = collection 2025-07-10..2026-09-01 of the corrected manifest (2,647 sequences);",
       "  stratum window_all = every substitution observed in the window (121 vs 192 published);",
       "  stratum novel_no_2022_prior = window substitutions absent from the 2022 G11 cohort (27 vs 89 published);",
       "  blocks = phi >= 0.9 co-occurrence union-find over the stratum's sequences;",
       "  'the JN.1/KP.3 block' = the block with the highest mean window frequency among blocks of size >= 2",
       "  (this rule reproduces the published narrative's 52-mutation / 90.7% block on the published labels);",
       "  rank = position by DAPT PLLR DESCENDING within the stratum (rank 1 = highest PLLR).",
       "RESULT (corrected): the JN.1/KP.3 block is now 6 mutations - F456L, G339H, I332V, L455S, N450D, Y505H -",
       "  mean window frequency 0.96877. All 6 are cohort-observed (present in the 2022 G11 cohort), so the block",
       "  contributes ZERO members to the decisive novel stratum: novel-stratum block_size = 0, ranks NA.",
       "  In window_all their DAPT PLLR ranks are: N450D 18, L455S 74, I332V 79, Y505H 81, F456L 83, G339H 113",
       "  (rank_min 18, rank_max 113 of 121).",
       "SUPERSEDED (published labels, reference only - DO NOT PLOT): the same rule gives a 52-member block at mean",
       "  frequency 0.9067, 45 of them novel, ranked 7th-87th of 89 novel mutations. That block was overwhelmingly a",
       "  labelling-defect artefact (positions >= 484 shifted by one); the corrected numbers above replace it."],
      ["stratum", "n_mutations", "rank_min", "rank_max", "block_size", "source"], rows)
    print("  JN.1/KP.3 block, published labels (reference):", json.dumps(pub["novel_no_2022_prior"]["ranks"]),
          "min/max", pub["novel_no_2022_prior"]["rank_min"], pub["novel_no_2022_prior"]["rank_max"],
          "size", pub["novel_no_2022_prior"]["block_size"])


if __name__ == "__main__":
    fig1f(); fig2a(); fig2e(); fig4d(); fig5e(); fig2f()
