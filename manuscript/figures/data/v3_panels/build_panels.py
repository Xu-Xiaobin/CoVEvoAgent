#!/usr/bin/env python3
"""Build the data/v3_panels/*.csv files of figure_draw_v3 (one file per new/changed panel, ready to plot).

Conventions (identical to v2's data/v4_panels/):
  * every CSV starts with `#` comment lines that state, line by line, the **source artifact path + JSON key path / column name**,
    so that any single cell can be recomputed by hand;
  * `NA` = the cell does not apply; a missing value is **never replaced by 0**;
  * read-only script: it touches no main repository file, it only writes the CSVs in this directory.

Usage: python3 build_panels.py           # rebuild every CSV
"""
import csv, json, os, sys, io

HERE = os.path.dirname(os.path.abspath(__file__))
# The upstream artifacts live under the workspace root. Point COVEVOAGENT_ROOT at
# your checkout; otherwise infer it from this file's location inside the release.
R = os.environ.get("COVEVOAGENT_ROOT") or os.path.abspath(
    os.path.join(HERE, "..", "..", "..", ".."))
OUT = HERE
def P(*a): return os.path.join(R, *a)

def load_json(rel):
    with open(P(rel), encoding="utf-8") as f:
        return json.load(f)

def read_text(rel):
    with open(P(rel), encoding="utf-8") as f:
        return f.read()

def write_csv(name, header_lines, header, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        for h in header_lines:
            f.write("# " + h + "\n")
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    print("wrote %-34s rows=%d" % (name, len(rows)))

# ---------------------------------------------------------------- Fig 1c
def fig1c():
    """Fig 1c - one artifact, one protocol (2026-09-18 correction).

    The first version of this table printed three different runs side by side: binding from
    r4_within_target_metrics.json (which is the `dms_sft_v3_stageA2` evaluation, i.e. the Stage A'
    ladder rung, site priors ON), expression from the G20 three-stage table (a second, unrelated
    run), and escape from the R1c no-prior retrain. The Open item asked the illustrator to pick one
    of two columns; the resolution is stronger: **the bars are ALL from the R1c no-prior retrain**,
    because that is the protocol the paper declares primary (R1a). The with-prior numbers stay in the
    table for provenance only and are NOT drawn - r4's escape column is the Stage A' rung
    (0.3098/0.1178/0.1185), which Fig 4d already shows, so drawing it here would tell one fact twice.
    """
    nop = load_json("esm_ft/esm_rbd_dapt/output/dms_sft/dms_sft_v3_r1c_noprior/eval_v3_independent/eval_dms_sft_v3.json")
    wp = load_json("esm_ft/esm_rbd_dapt/output/reviewer_response/r4_within_target_metrics.json")
    bt = nop["results"]["test"]["metrics"]["by_assay_target"]
    # locked values (spec v5 sec.1c); a mismatch means the artifact moved and the spec must move too
    LOCK = {("ACE2_binding", "Omicron_BA1"): 0.7347, ("ACE2_binding", "Omicron_BA2"): 0.6772,
            ("ACE2_binding", "Wuhan_Hu_1"): 0.5846,
            ("RBD_expression", "Omicron_BA1"): 0.7208, ("RBD_expression", "Omicron_BA2"): 0.7359,
            ("RBD_expression", "Wuhan_Hu_1"): 0.5560,
            ("LY_CoV1404_escape", "Omicron_BA1"): 0.2235, ("LY_CoV1404_escape", "Omicron_BA2"): 0.1525,
            ("LY_CoV1404_escape", "Wuhan_Hu_1"): 0.1198}
    MACRO = {"ACE2_binding": 0.6655, "RBD_expression": 0.6709, "LY_CoV1404_escape": 0.1653}
    rows = []
    for assay in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"):
        vals = []
        for t in ("Omicron_BA1", "Omicron_BA2", "Wuhan_Hu_1"):
            key = "%s|%s" % (assay, t)
            primary = bt[key]["spearman"]
            assert abs(primary - LOCK[(assay, t)]) < 5e-5, (key, primary)
            dep = wp["per_target"][key]["spearman"]         # deployed / Stage A' run, priors ON
            rows.append([assay, t, int(bt[key]["n_samples"]), round(primary, 4), round(dep, 4),
                         round(primary - dep, 4),
                         "primary = R1c no-prior retrain (spec v5 sec.1c); the with-prior column is a "
                         "DIFFERENT model and is not drawn (Fig 4d owns those numbers)"])
            vals.append(primary)
        m = sum(vals) / len(vals)
        assert abs(m - MACRO[assay]) < 5e-4, (assay, m)
        rows.append([assay, "macro_average", "NA", round(m, 4),
                     round(wp["macro_average"][assay]["spearman"], 4),
                     round(m - wp["macro_average"][assay]["spearman"], 4),
                     "macro over the three targets"])
    write_csv("fig1c_per_target.csv", [
        "Fig 1c (v5 numbering; 1e in the v4 spec) - v3 per-target within-target Spearman. **One source, one protocol**.",
        "SOURCE (the single primary source) esm_ft/esm_rbd_dapt/output/dms_sft/dms_sft_v3_r1c_noprior/eval_v3_independent/eval_dms_sft_v3.json",
        "KEY   results.test.metrics.by_assay_target['<assay>|<target>'].{spearman,n_samples}",
        "CONVENTION  primary value = the **R1c no-prior retrain** (that artifact's feature_stats zeroes site_total_escape / site_max_escape /",
        "      is_key_escape_site, i.e. the priors really are off). All three columns share one source and one protocol: binding 0.7347/0.6772/0.5846,",
        "      expression 0.7208/0.7359/0.5560, escape 0.2235/0.1525/0.1198; macro averages 0.6655/0.6709/0.1653.",
        "Reference column (provenance only, not drawn) esm_ft/esm_rbd_dapt/output/reviewer_response/r4_within_target_metrics.json",
        "      this artifact is the evaluation table of dms_sft_v3_stageA2 (= the Stage A' rung of the Fig 4d ladder, priors ON); its three columns are",
        "      binding 0.7267/0.6779/0.5996, expression 0.7104/0.7309/0.5680, escape 0.3098/0.1178/0.1185.",
        "      its escape column is the spec's † 0.310/0.118/0.118 - **already drawn in Fig 4d** - so Fig 1c no longer draws the † bar and",
        "      keeps one pointer sentence in the caption; binding/expression differ from the primary values by 0.001-0.016, which is a change of model, not of protocol.",
        "Deprecated column (a third protocol, removed) benchmark/results/g20_threestage/g20_threestage_table.tsv",
        "      the 'v3 SFT (regression)' row expression 0.6874/0.6969/0.5371 (the deployed regression head, priors ON),",
        "      which is also a different run from r4; as of 2026-09-18 it is no column of Fig 1c.",
        "NOTE  the rank-selected 0.230/0.084/0.011 belong only to the starting rung of the Fig 4d ladder and must not be used as values of this panel (T1/T2).",
        "CLOSED Open item 1 (approved by the user 2026-09-18): three mixed protocols -> collapsed onto the single no-prior source; the † bar leaves this panel.",
    ], ["assay", "target", "n", "spearman_primary_no_prior", "spearman_with_prior_reference_only",
        "difference", "note"], rows)


# ---------------------------------------------------------------- Fig 2a
def fig2a():
    s = load_json("esm_ft/esm_rbd_dapt/output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/compare_mlm_raw_vs_dapt.json")["summary_rows"]
    raw = next(r for r in s if r["variant"] == "raw"); dap = next(r for r in s if r["variant"] == "dapt")
    lin = load_json("esm_ft/esm_rbd_dapt/output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/compare_mlm_raw_vs_dapt_lineage.json")
    rows = [
        ["time_val", round(raw["time_val_perplexity"],4), round(dap["time_val_perplexity"],4),
         round(dap["time_val_perplexity"]-raw["time_val_perplexity"],4),
         round(100*(dap["time_val_perplexity"]-raw["time_val_perplexity"])/raw["time_val_perplexity"],1)],
        ["test", round(raw["test_perplexity"],4), round(dap["test_perplexity"],4),
         round(dap["test_perplexity"]-raw["test_perplexity"],4),
         round(100*(dap["test_perplexity"]-raw["test_perplexity"])/raw["test_perplexity"],1)],
    ]
    for split in ("time_val","test"):
        rm = lin["metrics_by_variant"]["raw"]["lineages"][split]["metrics"]
        dm = lin["metrics_by_variant"]["dapt"]["lineages"][split]["metrics"]
        deltas = []
        for k in rm:
            rl = [v for kk,v in rm[k].items() if kk.endswith("_loss")][0]
            dl = [v for kk,v in dm[k].items() if kk.endswith("_loss")][0]
            deltas.append((dl-rl, k))
        deltas.sort(reverse=True)
        rows.append(["lineages_%s" % split, len(rm), "NA", "NA",
                     "%d/%d improved; worst %s %.4f" % (sum(1 for d,_ in deltas if d<0), len(deltas), deltas[0][1], deltas[0][0])])
    write_csv("fig2a_mlm_perplexity.csv", [
        "Fig 2a (v5 numbering; formerly Fig 1c) - MLM perplexity, raw ESM2 vs DAPT.",
        "SOURCE: .../output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/compare_mlm_raw_vs_dapt.json",
        "KEY   summary_rows[<variant>].{time_val_perplexity,test_perplexity}",
        "SOURCE lineage: compare_mlm_raw_vs_dapt_lineage.json in the same directory",
        "KEY   metrics_by_variant.<raw|dapt>.lineages.<time_val|test>.metrics['<lineage>']['eval_<split>_lineage_<lineage>_loss']",
        "NOTE  the unique-haplotype recomputation and the values of the 165 test-only lineages are in docs/paper_figures_spec.md §1c (v4); this table carries the main bars only.",
    ], ["group","raw_esm2","dapt","delta","note_pct_or_lineage"], rows)

# ---------------------------------------------------------------- Fig 2b
def fig2b():
    rows = []
    with open(P("benchmark/results/g20_threestage/g20_threestage_table.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["target"] != "pooled": continue
            rows.append([r["assay"], r["stage"], int(r["n"]), round(float(r["spearman"]),4), r["p"]])
    write_csv("fig2b_threestage.csv", [
        "Fig 2b (v5 numbering; formerly Fig 1d) - three-stage pooled test Spearman (same position-holdout split).",
        "SOURCE: benchmark/results/g20_threestage/g20_threestage_table.tsv (target=pooled rows)",
        "NOTE  the SFT column is **v3** (0.690/0.7376/0.4542); the v2 numbers of the historical table in report §5 (0.471/0.569/0.446) must not appear in the figure.",
        "NOTE  pooled is a supplementary view only; the primary metric (within-target) is in fig1c_per_target.csv.",
    ], ["assay","stage","n","spearman_pooled","p"], rows)

# ---------------------------------------------------------------- Fig 2c
def fig2c():
    d = load_json("esm_ft/esm_rbd_dapt/output/p0_short_tasks/proteingym/eval.json")
    rows = []
    for key, label in (("binding","SPIKE_SARS2_Starr_2020_binding"),("expression","SPIKE_SARS2_Starr_2020_expression"),("mpro","R1AB_SARS2_Flynn_2022 (Mpro, off-domain)")):
        e = d[key]
        rows.append([label, key, e["n"], round(e["raw_spearman"],4), round(e["dapt_spearman"],4),
                     round(e["raw_spearman_bin"],4), round(e["dapt_spearman_bin"],4)])
    write_csv("fig2c_proteingym.csv", [
        "Fig 2c (v5 numbering; promoted from supplementary Fig S1 into the main figures) - ProteinGym zero-shot (pre-SFT DAPT, no DMS label leakage).",
        "SOURCE: esm_ft/esm_rbd_dapt/output/p0_short_tasks/proteingym/eval.json",
        "KEY   <assay>.{n,raw_spearman,dapt_spearman,raw_spearman_bin,dapt_spearman_bin}",
        "NOTE  continuous Spearman is the primary protocol; the binned variant (bin) is the alternative - pick one and declare it in the caption.",
        "NOTE  Mpro is the off-domain control: DAPT turns negative => domain adaptation is RBD-specific, not a generic LM improvement.",
    ], ["assay","key","n","raw_spearman","dapt_spearman","raw_spearman_binned","dapt_spearman_binned"], rows)

# ---------------------------------------------------------------- Fig 2d
def fig2d():
    d = load_json("esm_ft/esm_rbd_dapt/output/fitness_forecast/site_scores.json")
    rows = []
    for pos, v in sorted(d["sites"].items(), key=lambda kv: int(kv[0])):
        rows.append([pos, v["wt_aa"], round(v["max_pred_fitness_plus_escape"],4),
                     "%.6g" % v["max_gain"], v["n_mutations"], "|".join(v["flags"]) or "-"])
    write_csv("fig2d_landscape_sites.csv", [
        "Fig 2d (v5 numbering; formerly Fig 2f) - site-level input of the fitness landscape (both the heatmap and the structural annotation use this one table).",
        "SOURCE: esm_ft/esm_rbd_dapt/output/fitness_forecast/site_scores.json",
        "KEY   sites['<pos>'].{wt_aa,max_pred_fitness_plus_escape,max_gain,n_mutations,flags}",
        "NOTE  flags: jn1_defining = the I332V/L452W/N450D/V445H sites; legacy = E484K/N501Y.",
        "NOTE  structure file esm_ft/data/antibody/7MM0.pdb (a copy already exists in data/structure/ inside the package).",
        "NOTE  the JN.1/KP.3 block ranks are annotated in data/v4_panels/fig2f_jn1_block_rank.csv (0 members in the decisive 27-mutation layer; 18-113 out of 121 over the full window).",
    ], ["spike_position","wt_aa","max_pred_fitness_plus_escape","max_realized_gain","n_mutations","flags"], rows)

# ---------------------------------------------------------------- Fig 2e
def fig2e():
    muts = ["I332V","L452W","V445H","N450D","K356T","Q493E","L455S","F486P"]
    rows = []
    src = P("esm_ft/esm_rbd_dapt/output/fitness_forecast/mutation_weekly_frequency.tsv")
    with open(src, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["mutation"] in muts:
                rows.append([r["mutation"], r["week"], r["count"], r["week_total"], r["frequency"]])
    rows.sort(key=lambda x: (muts.index(x[0]), x[1]))
    write_csv("fig2e_topgain_trajectories.csv", [
        "Fig 2e (v5 numbering; formerly Fig 2c) - the 8 top-gain weekly frequency trajectories (all JN.1-defining mutations).",
        "SOURCE: esm_ft/esm_rbd_dapt/output/fitness_forecast/mutation_weekly_frequency.tsv (columns mutation,week,count,week_total,frequency)",
        "NOTE  8/8 are JN.1-defining mutations (N487D is 9th); the JN.1 dominance vertical line is 2023-11-12.",
        "NOTE  the \"decline\" of 2020-2021 is a denominator-dilution artefact (the denominator is the number of sequences tested that week).",
        "NOTE  the negative side of the protocol (only V445H reaches the predicted top 10% = 5th/366; K356T at the 85th percentile, Q493E at the 77th) goes into the caption as one sentence.",
    ], ["mutation","week","count","week_total","frequency"], rows)

# ---------------------------------------------------------------- Fig 2f
def fig2f():
    """Fig 2f - the two block counts are now separate columns (Open item 5, closed 2026-09-18).

    `n_blocks` is the number of frozen phi >= 0.9 blocks (698); the paired bootstrap does not resample
    those, it resamples the 528 clusters that actually carry candidates. The old table carried only
    698 under a name that invited reading it as the resampling unit, so the cluster count is now its
    own column, taken from the artifact that produced the CI.
    """
    src = os.path.join(OUT, "..", "v4_panels", "fig2e_persistence_decay.csv")
    lines = [l.rstrip("\n") for l in open(src, encoding="utf-8")]
    hdr_i = next(i for i,l in enumerate(lines) if not l.startswith("#"))
    header = lines[hdr_i].split(",") + ["n_bootstrap_clusters"]
    body = [l for l in lines[hdr_i+1:] if l.strip()]
    uc = load_json("agent/prospective_leg/user_cut_w1_2024_2025/user_cut_metrics.json")
    ncl = uc["user_cut"]["block_bootstrap_delta_rho_model_minus_baseline"]["n_clusters"]
    assert ncl == 528, ncl
    rows = []
    for l in body:
        r = l.split(",")
        assert r[header.index("n_blocks")] == "698", r     # frozen phi>=0.9 blocks, not the resampling unit
        assert r[header.index("n_bootstrap")] == "2000", r  # bootstrap draws
        rows.append(r + [ncl])
    write_csv("fig2f_persistence_decay.csv",
              ["Fig 2f (v5 numbering; formerly Fig 2e) - persistence decay: the carry-forward baseline decays with staleness vs the frozen model staying flat.",
               "SOURCE: the same file as data/v4_panels/fig2e_persistence_decay.csv (its numeric rows are reused byte for byte; its original header comments live in that file).",
               "COL   n_blocks = total number of frozen phi>=0.9 blocks (698, **not** the resampling unit); n_bootstrap = number of bootstrap draws (2000);",
               "      n_bootstrap_clusters = number of clusters actually resampled by the paired block bootstrap = 528 (the candidate-carrying clusters),",
               "      SOURCE agent/prospective_leg/user_cut_w1_2024_2025/user_cut_metrics.json",
               "      KEY   user_cut.block_bootstrap_delta_rho_model_minus_baseline.n_clusters",
               "NOTE  the in-figure parenthetical note is meant to read: block bootstrap over the 528 candidate-carrying clusters",
               "      (698 frozen phi>=0.9 blocks in total) - both numbers must appear, each in its own place.",
               "CLOSED Open item 5 (approved by the user 2026-09-18): 698 and 528 in one column invite confusion -> split into two columns."] + lines[:hdr_i],
              header, rows)

# ---------------------------------------------------------------- Fig 3e
def fig3e():
    d = load_json("esm_ft/esm_rbd_dapt/output/antigenic_cartography_v2/g23_p2_titers.json")
    rows = []
    for r in d["DAPT"]["rows"]:
        name = r["variant"]; raw = next(x for x in d["raw_ESM2"]["rows"] if x["variant"] == name)
        rows.append([name, r["n_haplotypes"], "%.4f" % r["embedding_dist_to_B1"],
                     "%.4f" % raw["embedding_dist_to_B1"],
                     r["antigenic_dist_human"], r["antigenic_dist_merged"]])
    write_csv("fig3e_distance_resolution.csv", [
        "Fig 3e (new panel in v5) - distance resolution: cross-era antigenic jumps are resolvable in DAPT space and collapse to a constant in raw space.",
        "SOURCE: esm_ft/esm_rbd_dapt/output/antigenic_cartography_v2/g23_p2_titers.json",
        "KEY   DAPT.rows[] / raw_ESM2.rows[]: {variant,n_haplotypes,embedding_dist_to_B1,antigenic_dist_human,antigenic_dist_merged}",
        "NOTE  embedding distance = 1 - cos(centroid, B.1 centroid); antigenic distance = Grewar Table S1 (D614G anchor).",
        "NOTE  DAPT dynamic range 0.0003-0.1943 vs raw 0.0001-0.0054; in the XBB/EG.5/JN.1 era DAPT 0.1347-0.1943 vs raw 0.0035-0.0054.",
        "NOTE  the P1b directional cosine is banned (it belongs to the forecasting claim already demoted to S7, where its null model ties).",
    ], ["variant","n_haplotypes","dapt_embedding_dist_to_B1","raw_embedding_dist_to_B1","antigenic_dist_human","antigenic_dist_merged"], rows)

# ---------------------------------------------------------------- Fig 4a
def fig4a():
    rows = []
    with open(P("benchmark/results/g21_summary_table.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append([r["method"], r["task"], r["pooled_spearman"], r["per_target_range"], r["note"]])
    reg = {}
    for task in ("bind","expr","escape"):
        reg[task] = load_json("benchmark/results/g21_alignment/e2vd_regression/%s/summary.json" % task)
    for task, label in (("bind","ACE2_binding"),("expr","RBD_expression"),("escape","LY_CoV1404_escape")):
        o = reg[task]["overall"]
        pt = reg[task].get("per_target", {})
        rows.append(["E2VD-reg (our split)", label, round(o["spearman"],4),
                     " / ".join("%s %.3f" % (k, v["spearman"]) for k, v in pt.items()), "E2VD architecture retrained on our position-holdout split"])
    write_csv("fig4a_baseline_regression.csv", [
        "Fig 4a (v5 numbering; formerly 4a-i) - quantitative regression comparison on the same split (per-target protocol is primary).",
        "SOURCE: benchmark/results/g21_summary_table.tsv (method,task,pooled_spearman,per_target_range,note)",
        "SOURCE: benchmark/results/g21_alignment/e2vd_regression/<bind|expr|escape>/summary.json → overall.spearman / per_target.*.spearman",
        "NOTE  the pooled 0.704 of MLAEP escape is cross-target baseline inflation; per-target 0.04/-0.06/0.04 => the figure must be plotted per-target.",
        "NOTE  EVEscape is null on monoclonal DMS (pooled -0.026); its emergence value (0.151) is another endpoint and is not in this figure.",
    ], ["method","task","pooled_spearman","per_target_range","note"], rows)

# ---------------------------------------------------------------- Fig 4c
def fig4c():
    rows = []
    for task in ("escape","expr","bind"):
        for arm in ("customize","esm2"):
            p = "benchmark/results/g21_alignment/e2vd_home/%s/%s/dual/summary.json" % (task, arm)
            if not os.path.exists(P(p)):
                rows.append([task, arm, "NA","NA","NA","NA","artifact absent (bind/customize: demo rows carry no sequences)"]); continue
            d = load_json(p)
            rows.append([task, arm, round(d["val_auc"]["mean"],4), round(d["val_auc"]["std"],4),
                         round(d["test_corr"]["mean"],4), round(d["test_spearman"]["mean"],4),
                         "E2VD home data & folds"])
    write_csv("fig4c_backbone_attribution.csv", [
        "Fig 4c (new panel in v5) - attribution of the gap: not the backbone, but the architecture/features and the protocol.",
        "SOURCE: benchmark/results/g21_alignment/e2vd_home/<escape|expr|bind>/<customize|esm2>/dual/summary.json",
        "KEY   {val_auc:{mean,std}, test_corr:{mean,std}, test_spearman:{mean,std}}",
        "NOTE  customize = E2VD's in-house PLM embedding; esm2 = our ESM2-650M embedding; every other setting follows their official fold protocol.",
        "NOTE  the official reference (escape) 0.8711 / 0.6970 has been reproduced => the tie is not the product of a failed reproduction.",
        "NOTE  the control on our split side (their architecture 0.199/0.281/-0.029) is in fig4a_baseline_regression.csv.",
    ], ["task","backbone_arm","val_auc_mean","val_auc_std","test_corr_mean","test_spearman_mean","note"], rows)

# ---------------------------------------------------------------- Fig 4d
def fig4d():
    rows = []
    with open(os.path.join(OUT, "..", "stage_ladder.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            stage = r["stage"]
            role = ("solid" if stage in ("v3_reg_head","stage_A_prime","stage_C") else
                    "arrow_note" if stage == "v3_rank_head" else "note_only")
            rows.append([stage, r["BA.1"], r["BA.2"], r["Wuhan"], r["note"], role])
    write_csv("fig4d_escape_ladder.csv", [
        "Fig 4d (v5 numbering; formerly 4b-i) - escape-repair ladder: 3 solid bars + 1 arrow note (the grey falsification band was withdrawn on the user's instruction on 2026-09-19; the three controlled negatives are now carried by the 4d caption).",
        "SOURCE: data/stage_ladder.tsv (stage,BA.1,BA.2,Wuhan,note)",
        "ROLE  solid = only these three bars are drawn (v3_reg_head → stage_A_prime → stage_C); arrow_note = head swap (zero retraining, showing that part of the original failure was an evaluation artefact); note_only = was the grey falsification band, from 2026-09-19 it goes into the caption only and takes no bar (R0: a purely negative fact takes no main-figure area).",
        "NOTE  the whole ladder is marked † (rank-selected protocol + label priors); the primary no-prior protocol is in fig1c_per_target.csv.",
        "NOTE  'the priors alone reach 0.314 on BA.1'; 'C110 0.310 first panel antibody above 0.3; C002 +0.067' (multi-antibody panel S14).",
        "NOTE  the structural inset sits inside the ladder: 7MM0 coloured by min C-alpha distance to Fv (data/structure/bebtelovimab_epitope_distances.tsv).",
    ], ["stage","BA.1","BA.2","Wuhan","note","draw_role"], rows)

# ---------------------------------------------------------------- Fig 4e / S18
def _spearman_stats(vals):
    n = len(vals); k = sum(1 for v in vals if v > 0)
    try:
        from scipy.stats import beta
        lo = float(beta.ppf(0.025, k + 0.5, n - k + 0.5)) if k > 0 else 0.0
        hi = float(beta.ppf(0.975, k + 0.5, n - k + 0.5)) if k < n else 1.0
    except Exception:
        lo = hi = float("nan")
    return n, k, sum(vals) / float(n), min(vals), max(vals), lo, hi


def _sign_boundary_rows():
    """Per-selection rows of the v2 sign-boundary panel CSV (H3N2 / rabies / Lassa)."""
    path = P("report", "figure_draw_v2", "data", "v4_panels", "fig4d_sign_boundary.csv")
    with open(path, encoding="utf-8") as f:
        lines = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(lines))


def fig4e():
    """Fig 4e - monoclonal-only sign boundary (rebuilt 2026-09-19 on the user's instruction).

    The serum arm left this panel for Supplementary Fig. S18. Every monoclonal dataset stays,
    including the two that do not support the headline (Lassa negative, rabies not significant) and
    the within-SARS-CoV-2 row: keeping only the positive antigens would hide the null on our own
    virus. The within-virus row is the RAW pooled value; the DAPT counterpart is recorded too, so
    the panel cannot silently mix the two protocols again (trap T15).
    """
    sb = _sign_boundary_rows()
    def pull(pred):
        return [float(r["spearman"]) for r in sb if pred(r) and r["target_id"] != "ALL_TARGETS"]

    sets = [("H3N2_HK19", "h3", pull(lambda r: r["panel_label"] == "H3N2_HK19"), 31, 31, 0.1181),
            ("rabies_G", "rabies", pull(lambda r: r["dataset"] == "rabies"), 8, 6, 0.0545),
            ("Lassa_GPC", "lassa", pull(lambda r: r["dataset"] == "lassa"), 6, 2, -0.0142)]
    h5 = load_json("esm_ft/esm_rbd_dapt/output/g46_r1_h5n1/per_selection.json")
    rs = load_json("esm_ft/esm_rbd_dapt/output/g46_r4_rsv/analysis.json")
    sets.insert(1, ("H5N1_HA", "h5n1",
                    [v["rho_raw"] for k, v in h5.items() if k.startswith("mAb")], 9, 7, 0.0206))
    sets.insert(2, ("RSV_F", "rsv_f",
                    [v["rho_raw"] for k, v in rs.items() if k.startswith("mAb")], 7, 6, 0.0506))

    g20 = load_json("benchmark/results/g20_threestage/g20_threestage_report.json")
    pooled = g20["results"]["LY_CoV1404_escape"]["pooled"]
    raw, dapt = pooled["raw_esm_pllr"], pooled["dapt_pllr"]
    assert raw["n"] == 778 and dapt["n"] == 778, (raw["n"], dapt["n"])
    assert abs(raw["spearman"] - 0.0113392) < 5e-6, raw["spearman"]
    assert abs(dapt["spearman"] + 0.0558067) < 5e-6, dapt["spearman"]

    long_rows, stat_rows, LOCK = [], [], {}
    for key, src, vals, n, k, mean in sets:
        assert len(vals) == n, (key, len(vals), n)
        assert sum(1 for v in vals if v > 0) == k, (key, k)
        nn, kk, m, lo, hi, jlo, jhi = _spearman_stats(vals)
        assert abs(m - mean) < 2e-3, (key, m, mean)
        LOCK[key] = (jlo, jhi)
        for i, v in enumerate(vals):
            long_rows.append([key, "%s_%02d" % (key, i + 1), "%.6f" % v, "per_antibody"])
        stat_rows.append([key, src, nn, kk, "%.4f" % m, "%.4f" % lo, "%.4f" % hi,
                          "%.4f" % jlo, "%.4f" % jhi, "per_antibody",
                          "positive / n = %d/%d" % (kk, nn)])
    long_rows.append(["SARS_CoV_2", "pooled_raw_esm_pllr", "%.6f" % raw["spearman"], "summary"])
    stat_rows.append(["SARS_CoV_2", "g20_threestage|LY_CoV1404_escape|pooled",
                      raw["n"], "", "%.4f" % raw["spearman"], "", "", "", "", "summary",
                      "raw pooled escape axis, p = %.3f; DAPT counterpart %.4f (p = %.3f)"
                      % (raw["p"], dapt["spearman"], dapt["p"])])
    # the intervals are pinned: a silent change in scipy or in the data must fail the build
    assert abs(LOCK["H3N2_HK19"][0] - 0.9228) < 1e-3, LOCK["H3N2_HK19"]
    assert abs(LOCK["H5N1_HA"][0] - 0.4562) < 1e-3, LOCK["H5N1_HA"]
    assert abs(LOCK["RSV_F"][0] - 0.4992) < 1e-3, LOCK["RSV_F"]
    assert abs(LOCK["rabies_G"][0] - 0.4084) < 1e-3, LOCK["rabies_G"]
    assert abs(LOCK["Lassa_GPC"][1] - 0.7136) < 1e-3, LOCK["Lassa_GPC"]

    write_csv("fig4e_monoclonal_sign.csv", [
        "Fig 4e (v5 numbering) - a **monoclonal-only** sign boundary (rebuilt 2026-09-19: the serum arm has left this panel → Supplementary Fig. S18).",
        "SOURCE A: data/v4_panels/fig4d_sign_boundary.csv (H3N2 HK19 31 rows / rabies 8 rows / Lassa 6 rows, per-selection rho).",
        "SOURCE B: esm_ft/esm_rbd_dapt/output/g46_r1_h5n1/per_selection.json (H5N1: 9 monoclonals + 13 sera; this table takes the mAb| entries).",
        "SOURCE C: esm_ft/esm_rbd_dapt/output/g46_r4_rsv/analysis.json (RSV F: 7 monoclonals + 5 human sera; this table takes the mAb| entries).",
        "SOURCE D: benchmark/results/g20_threestage/g20_threestage_report.json → results.LY_CoV1404_escape.pooled.raw_esm_pllr (the row for our own virus).",
        "NOTE  the whole table uses raw-ESM2 site PLLR (zero-shot, no adaptation, no fine-tuning); the row for our own virus takes the **raw** pooled value (+0.0113, n=778, p=0.752) and its DAPT counterpart -0.0558 (p=0.120) is recorded in row_stats - an earlier version mixed the raw row with a DAPT summary value in the same panel (trap T15).",
        "NOTE  Lassa (-0.014, 2/6) and rabies (+0.054, 6/8, sign test p = 0.29) **must stay in the table**: keeping only the positive antigens means cherry-picking everywhere except our own virus.",
        "NOTE  the serum arm (H3N2 Perth09 0/20, H5N1 11/13, RSV F 5/5) is in figS18_serum_arm.csv.",
    ], ["antigen", "label", "spearman", "row_kind"], long_rows)

    write_csv("fig4e_row_stats.csv", [
        "Fig 4e - per-antigen statistics (paired with fig4e_monoclonal_sign.csv; the Jeffreys 95% intervals are recomputed with scipy.stats.beta and asserted against the locked values at build time).",
        "WARN  the Jeffreys intervals used to be labelled Jeffreys in the panel yet were computed as uniform-prior tails (31/31 printed 0.89, 20/20 printed 0.84) - corrected on 2026-09-19 to true Jeffreys (31/31 = 0.923-1.000).",
        "NOTE  LOCK: H3N2 0.9228-1.0000 / H5N1 0.4562-0.9507 / RSV F 0.4992-0.9841 / rabies 0.4084-0.9440 / Lassa 0.0768-0.7136.",
        "NOTE  after virus-level BH correction none is significant (rabies p = 0.4337, Lassa 0.6875, h3 0.4824); the selections within one dataset are correlated ⇒ 31/31 is not 31 independent tests.",
    ], ["antigen", "source", "n", "n_positive", "mean_spearman", "range_low", "range_high",
        "jeffreys_lo", "jeffreys_hi", "row_kind", "note"], stat_rows)


def figS18():
    """Fig S18 - the polyclonal serum arm that left panel 4e (2026-09-19).

    A negative fact needs a home: the serum data is relocated here rather than deleted, so the
    manuscript can point at it and nobody can read panel 4e as "naturalness never tracks serum".
    """
    sb = _sign_boundary_rows()
    per = [float(r["spearman"]) for r in sb
           if r["panel_label"] == "H3N2_Perth09" and r["target_id"] != "ALL_TARGETS"]
    h5 = load_json("esm_ft/esm_rbd_dapt/output/g46_r1_h5n1/per_selection.json")
    rs = load_json("esm_ft/esm_rbd_dapt/output/g46_r4_rsv/analysis.json")
    sets = [("H3N2_Perth09", "H3N2 HA Perth09 (serum-like selections)", per, 20, 0, -0.1099),
            ("H5N1_sera", "H5N1 HA (13 sera: cattle + mRNA-vaccine mouse)",
             [v["rho_raw"] for k, v in h5.items() if k.startswith("serum")], 13, 11, 0.0925),
            ("RSV_F_human_sera", "RSV F (5 human sera)",
             [v["rho_raw"] for k, v in rs.items() if k.startswith("serum")], 5, 5, 0.1058)]
    rows = []
    for key, lab, vals, n, k, mean in sets:
        assert len(vals) == n, (key, len(vals), n)
        assert sum(1 for v in vals if v > 0) == k, (key, k)
        nn, kk, m, lo, hi, jlo, jhi = _spearman_stats(vals)
        assert abs(m - mean) < 2e-3, (key, m, mean)
        rows.append([key, lab, nn, kk, "%.4f" % m, "%.4f" % lo, "%.4f" % hi,
                     "%.4f" % jlo, "%.4f" % jhi,
                     "0/20 negative (Jeffreys 0.883-1.000 for the negative side)" if kk == 0 else ""])
    write_csv("figS18_serum_arm.csv", [
        "Fig S18 - the **polyclonal serum arm** moved out of 4e (2026-09-19). The monoclonal-vs-serum dichotomy of H3N2 did not reproduce across R1-R5: H5N1 sera +0.093 (11/13 positive), RSV F human sera +0.106 (5/5 positive).",
        "SOURCE: data/v4_panels/fig4d_sign_boundary.csv (Perth09 20 rows); g46_r1_h5n1/per_selection.json (serum| 13 rows); g46_r4_rsv/analysis.json (serum| 5 rows).",
        "NOTE  the same protocol as 4e (raw-ESM2 site PLLR); the purpose of this table is \"sera do not follow the monoclonal rule\", not supporting evidence.",
        "NOTE  Jeffreys 95% recomputed: Perth09 0/20 → positive side 0.000-0.117 (negative side 0.883-1.000); H5N1 11/13 → 0.591-0.967; RSV F 5/5 → 0.621-1.000.",
    ], ["dataset", "label", "n", "n_positive", "mean_spearman", "range_low", "range_high",
        "jeffreys_lo", "jeffreys_hi", "note"], rows)


# ---------------------------------------------------------------- Fig 5a
def fig5a():
    r6 = load_json("esm_ft/esm_rbd_dapt/output/reviewer_response/r6_prevalence_baseline.json")
    r7 = load_json("esm_ft/esm_rbd_dapt/output/r7_demo/r7_deployment_report.json")
    rows = []
    for thr in ("0.0005","0.001","0.005","0.01"):
        ab = r6["alarm_burden"][thr]
        rows.append(["alarm_burden", thr, ab["n_cohort_crossed_in_2023"], ab["n_alerts_before_jn1_dominance"],
                     ab["n_after_dapt_plausibility_filter"], "filter_reduction=%.4f prev_only_false_alert_rate=%.2f"
                     % (ab["filter_reduction"], ab["false_alert_rate_prev_only"])])
    for thr in ("0.0005","0.001","0.005","0.01"):
        rows.append(["threshold_sensitivity", thr, r6["sensitivity"][thr]["jn1_hit_rate"], "", "",
                     "share of the 4 JN.1-defining mutations hit before dominance"])
    rows.append(["dominance_definition", "JN.1", "2023-11-12", "", "", r6["dominance_definition"]])
    agg = r6["system_r7"]["aggregate"]
    rows.append(["summary_box", "system_r7", agg["n_scored_by_v3"], agg["n_plausible_dapt_topdecile"], agg["model_only_top1pct_new_hits"],
                 "of %d lineage-defining RBD mutations; unmeasured=%s; plausible_share=%.2f" % (agg["n_voc_rbd_mutations"], ",".join(agg["n_unmeasured"]), agg["plausible_share"])])
    # JN.1 mutation first-cross dates: r6 (corrected) is primary; r7 adds K356T/Q493E
    for m, v in r6["jn1"]["0.001"].items():
        rows.append(["mutation_first_cross", m, v["first_cross"], "%.1f" % v["lead_weeks"], "", "r6 prevalence baseline (corrected labels)"])
    r7dates = {x["mutation"]: x for x in r7["jn1_alerting"]}
    for m in ("K356T", "Q493E"):
        if m in r7dates:
            rows.append(["mutation_first_cross", m, r7dates[m]["first_rising_week"], r7dates[m]["lead_weeks"], "",
                         "r7 deployment report (not in the r6 JN.1 set)"])
    rows.append(["discrepancy", "N450D", "r6: 2020-08-17", "r7: %s" % r7dates.get("N450D", {}).get("first_rising_week", "NA"), "",
                 "the two files disagree; **recomputed on the in-package weekly frequency table with the single criterion below, r6 is right** (N450D first >=0.1% = 2020-08-17, count=2); r7's 2023-10-09 is a reading inside the batch window, not the first crossing. The figure uses r6 and states the criterion."])
    # --- crossing rule, derived (read-only) from the in-package weekly series (Open item 2, closed 2026-09-18)
    SERIES = "esm_ft/esm_rbd_dapt/output/fitness_forecast/mutation_weekly_frequency.tsv"
    MUTS6 = ("I332V", "L452W", "V445H", "N450D", "K356T", "Q493E")
    hist = {}
    with open(P(SERIES), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["mutation"] in MUTS6:
                hist.setdefault(r["mutation"], []).append((r["week"], int(r["count"]), float(r["frequency"])))
    LOCK_CROSS = {"I332V": "2023-10-09", "L452W": "2023-10-09", "V445H": "2023-10-09",
                  "N450D": "2020-08-17", "K356T": "2020-08-10", "Q493E": "2024-01-01"}
    for m in MUTS6:
        w, c, fr = sorted(hist[m])[0] if False else min([x for x in hist[m] if x[2] >= 0.001])
        assert w == LOCK_CROSS[m], (m, w)
        rows.append(["mutation_first_cross_rule", m, w, "count=%d" % c, "f=%.5f" % fr,
                     "rule: first week at >= 0.1%% weekly frequency (%s)" % SERIES])
    # N450D and K356T cross once, sporadically; K356T only reaches volume later - the figure must not
    # print those two dates as if they were the same kind of event as the 2023-10-09 crossings
    kw = min([x for x in hist["K356T"] if x[1] >= 100 and x[2] >= 0.001])
    assert kw[0] == "2022-10-10", kw
    rows.append(["mutation_first_cross_rule", "K356T_volume", kw[0], "count=%d" % kw[1], "f=%.5f" % kw[2],
                 "first week at >= 0.1%% **with >= 100 sequences** (sustained, not sporadic)"])
    for v in r7["variant_reports"]:
        rows.append(["lineage_dominance_start", v["variant"], v["dominance_first_week"], "%d weeks" % v["dominance_weeks"],
                     "peak %.3f @%s" % (v["peak_freq"], v["peak_week"]), "r7 deployment report: first week with >=10%% weekly frequency"])
    write_csv("fig5a_triage_dominance.csv", [
        "Fig 5a (v5 numbering; formerly 5a-i background bands + 5a-ii) - **deployment scoreboard** (rebuilt 2026-09-19, deduplication option A): 7 lineage-dominance grey bands + crossing dates and criterion + alarm burden/sensitivity + zero lead time. **This panel no longer draws weekly frequency curves** (the original 6 were a subset of the eight in 2e, same source, same axis, same vertical line; see PROTOCOL §9.4b).",
        "SOURCE: esm_ft/esm_rbd_dapt/output/reviewer_response/r6_prevalence_baseline.json",
        "KEY   alarm_burden['<thr>'].{n_cohort_crossed_in_2023,n_alerts_before_jn1_dominance,n_after_dapt_plausibility_filter,filter_reduction,false_alert_rate_prev_only}",
        "KEY   sensitivity['<thr>'].jn1_hit_rate ; jn1['0.001']['<mut>'].{first_cross,lead_weeks} ; system_r7.aggregate",
        "SOURCE dominance & K356T/Q493E: esm_ft/esm_rbd_dapt/output/r7_demo/r7_deployment_report.json (variant_reports[].{dominance_first_week,dominance_weeks,peak_freq,peak_week}, jn1_alerting[])",
        "NOTE  lead time = 0 (the prevalence-only baseline alerts on the same day, 2023-10-09); only three of the four JN.1 mutations first rise on that day.",
        "NOTE  threshold sensitivity must be shown together with the hit rate: 0.05%/0.1% hit all four; 0.5%/1% miss all of them before dominance.",
        "OPEN  the two dates for N450D disagree (r6 vs r7); see the discrepancy row.",
    ], ["kind","key","value_a","value_b","value_c","note"], rows)

# ---------------------------------------------------------------- Fig 5d
def fig5d():
    rows = []
    cal = load_json("agent/scheduler/alarm_calibration.json")
    c = cal["checks"]["calibration"]
    rows.append(["calibration","n_weekly_cutoffs", c["n_weekly_cutoffs"], "", "", "rising-count distribution=%s" % json.dumps(c["rising_count"])])
    rows.append(["calibration","first_draft_threshold", c["first_draft_threshold"], c["first_draft_false_alarm_rate"], "", "false-alarm rate of the first draft threshold"])
    for name in ("control","small_injection","injected"):
        s = cal[name]
        rows.append(["scenario", name, s.get("n_rising"), s.get("alarm"), s.get("units_ramped", "NA"), s.get("reading", s.get("basis",""))])
    rows.append(["verdict","alarm_calibration", cal["verdict"], "", "", "fires_on_large_injected_drift=%s silent_on_control=%s silent_on_small=%s" % (cal["checks"]["fires_on_large_injected_drift"], cal["checks"]["silent_on_control"], cal["checks"]["silent_on_small_injection"])])
    st = load_json("agent/scheduler/state.json")
    rows.append(["deployment_tick","state", st["series_as_of"], st["ticks"], "", "last_run=%s" % json.dumps(st["last_run"])])
    q = [json.loads(l) for l in open(P("agent/scheduler/queue.jsonl"), encoding="utf-8") if l.strip()]
    if q:
        last = q[-1]
        rows.append(["deployment_tick","queued_batch", last.get("trigger", {}).get("as_of"), last.get("trigger", {}).get("n_rising"), last.get("kind"), "job=%s status=%s" % (last.get("job"), last.get("status"))])
    dl = load_json("agent/orchestration/decision_ledger.json")
    rows.append(["ledger","decision_ledger", json.dumps(dl, ensure_ascii=False)[:200], "", "", "see report §26: the ledger exactly reproduces the qc_report.json counts of the four batches"])
    write_csv("fig5d_alarm_and_ledger.csv", [
        "Fig 5d (new panel in v5) - scheduling and alarm calibration (+ one row for the L1 decision ledger).",
        "SOURCE: agent/scheduler/alarm_calibration.json (checks.calibration / control / small_injection / injected / verdict)",
        "SOURCE: agent/scheduler/state.json (series_as_of,ticks,last_run), agent/scheduler/queue.jsonl (last line = the batch job queued at the first deployment)",
        "SOURCE: agent/orchestration/decision_ledger.json (7 ingest gates × 4 batches ledger)",
        "NOTE  jobs carry kind=measurement + no_forecast=true => the loop never scores, and the GPU jobs are still submitted by the operator.",
        "NOTE  registry.json: weekly_brief 7d / alarm_calibration 90d / trigger_batch 1d; throttle: the alarm is the only entry point + hysteresis.",
    ], ["kind","key","value_a","value_b","value_c","note"], rows)

# ---------------------------------------------------------------- Fig 5e
def fig5e():
    rows = []
    txt = read_text("Agent/output/real_v2/paper_table.md")
    for line in txt.splitlines():
        if line.startswith("|") and "Briefs" not in line and "---" not in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 6:
                rows.append(["brief_mode", cells[0], cells[1], cells[2], cells[3], cells[4], cells[5]])
    ab = load_json("Agent/output/toolset_ab_real4/toolset_ab.json")
    s = ab.get("summary", {})
    rows.append(["toolset_ab","8-tool vs 11-tool", json.dumps(s, ensure_ascii=False)[:240], "", "", ""])
    l5 = load_json("agent/l5_metric/v3_RESULT.json")
    sc = l5.get("score", {})
    rows.append(["self_audit","l5_v3", json.dumps(sc, ensure_ascii=False)[:240], "", "", l5.get("verdict","")])
    lag = load_json("agent/prospective_leg/g29_frequency_forecast/lag_stats.json")
    rows.append(["availability","g29_lag_stats", json.dumps(lag, ensure_ascii=False)[:240], "", "", "submission-date availability; the collection-date-only protocol inflates rho by +0.175"])
    write_csv("fig5e_delivery_audit.csv", [
        "Fig 5e (v5 numbering; formerly 5e, now also carrying the toolset A/B and the G29 self-reported inflation) - delivery audit.",
        "SOURCE: Agent/output/real_v2/paper_table.md (provenance / unbacked / abstention / length over three modes × 4 real batches × 3 seeds)",
        "SOURCE: Agent/output/real_v1/results.json (pre-fix evidence; a copy is also in data/v4_extra/ inside the package)",
        "SOURCE: Agent/output/toolset_ab_real4/toolset_ab.json (the eight-tool vs eleven-tool arms)",
        "SOURCE: agent/l5_metric/v3_RESULT.json (the preregistered evaluation of the auditor itself: recall 1.00, precision 0.5185, Wilson lower bound 0.3399 < 0.50 => NOT CLAIMED)",
        "SOURCE: agent/prospective_leg/g29_frequency_forecast/lag_stats.json (submission-date availability: median lag 3 weeks / p90 27)",
        "NOTE  99.8% belongs to the eight-tool experiment (1/416); the eleven-tool A/B gives 99.22% (3/397) - both protocols must be stated.",
        "NOTE  audit finding: the escape_z >= 1.5 of the template briefs exists in no artifact, yet it drives flag_escape in 4/4 briefs.",
    ], ["kind","key","value_a","value_b","value_c","value_d","value_e"], rows)

# ---------------------------------------------------------------- Fig 5f
def fig5f():
    rows = []
    v3man = read_text("agent/prospective_leg/prereg_v3/MANIFEST_V3.sha256")
    reh = load_json("agent/prospective_leg/prereg_v3/eval_v3_rehearsal/evaluation_rehearsal.json")
    pc = reh["published_comparison"]; n_ok = sum(1 for x in pc if x["match"])
    rows.append(["gate1_preregistration","G27 prereg v3", "frozen_predictions_v3.json",
                 "manifest lines=%d" % len([l for l in v3man.splitlines() if l.strip()]),
                 "rehearsal reproduces %d/%d published metrics (payload_sha256_verified=%s, n_seq=%d)" % (n_ok, len(pc), reh["result"]["payload_sha256_verified"], reh["result"]["outcome_window"]["n_sequences"]),
                 "the outcome evaluation still awaits a GISAID export of >=2026-09-12; mismatches = superseded first-run values"])
    ca = load_json("agent/info_chain_audit/chain_audit.json")
    cells = [c for row in ca["rows"] for c in row.get("cells", {}).values()]
    st = {}
    for c in cells: st[c.get("status")] = st.get(c.get("status"), 0) + 1
    rows.append(["gate2_info_chain","G31 probe table", "rows=%d" % len(ca["rows"]), json.dumps(st, ensure_ascii=False),
                 "artifacts hashed=%d" % len(ca.get("artifacts", [])), "boundaries=%s" % ",".join(ca.get("boundaries", []))])
    vr = load_json("agent/verifier/verify_report.json")
    docs = vr["summary"]["documents"]
    tot = sum(d["n_tokens"] for d in docs.values()); unb = sum(d["n_unbacked_distinct"] for d in docs.values())
    cl = vr["summary"].get("claims", {})
    rows.append(["gate3_doc_verifier", "verify_docs.py",
                 "documents=%d (EN/ZH pairs)" % len(docs),
                 "unbacked distinct numbers=%d" % unb,
                 "claims %s/%s pass" % (cl.get("n_pass", "NA"), cl.get("n", "NA")),
                 "numeric tokens=%d (as of 2026-09-18; volatile - rerun at freeze time)" % tot])
    l5 = load_json("agent/l5_metric/v3_RESULT.json")
    # 2026-09-19: the score and the verdict reading used to be cut at 200/160 characters, which left
    # the JSON unterminated in the CSV (`"precision_` and nothing after it) - a panel that reads this
    # cell cannot parse it. Full values now; the CSV is a copy of the artifact, not a summary.
    rows.append(["gate4_self_audit_stoploss","L5 v1-v3", json.dumps(l5.get("score", {}), ensure_ascii=False), l5.get("verdict", ""),
                 l5.get("verdict_reading", ""), "v1 precision 0.625 < 0.70; v2 UNDERPOWERED; v3 precision Wilson LB 0.3399 < 0.50"])
    write_csv("fig5f_self_audit_gates.csv", [
        "Fig 5f (new panel in v5) - the four self-audit gates (preregistration / information-chain probes / document verifier / stop-loss on our own evaluation).",
        "SOURCE gate1: agent/prospective_leg/prereg_v{2,3}/ (frozen_predictions_v{2,3}.json, MANIFEST*.sha256, PREREGISTRATION*.md)",
        "SOURCE gate2: agent/info_chain_audit/chain_audit.json (rows[].cells[].status, artifacts)",
        "SOURCE gate3: agent/verifier/verify_report.json (summary.documents[].n_tokens/n_unbacked_distinct)",
        "SOURCE gate4: agent/l5_metric/{v3_RESULT.json, prereg_v3.json, defect_set_v3.json, L5_METRIC.md}",
        "NOTE  this panel shows the audit machinery and its own results, not model capability; 52 PASS only proves \"statements are backed by artifacts\", it does not mean the conclusions are right.",
        "COL   gate3's headline uses **invariants** (six documents / 0 unbacked numbers / 18-18 claims passing);",
        "      the token count changes as the documents grow (2026-09-18 = 32,136), so it is a dated footnote only and not a headline number of the panel.",
        "CLOSED Open item 3 (approved by the user 2026-09-18): the panel carries invariants instead, and the token count moves to the caption with its date.",
    ], ["gate","artifact","value_a","value_b","value_c","value_d"], rows)

# ---------------------------------------------------------------- Fig S11 (v5: emergence zero signal)
def figS11():
    """S11 = the demoted 2a+2b pair: four-origin emergence replay + the quartile expansion.

    Read from the package's own v4 copy of the replay table (whose provenance header names the four
    r9a emergence_replay.json files) and from the G11 fitness_forecast report, which is the only
    artifact that carries the quartile expansion rates and the chi-square.
    """
    src = os.path.join(HERE, "..", "v4_panels", "fig2a_emergence_origins.csv")
    rows = []
    with open(src, encoding="utf-8") as f:
        hdr = None
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            if hdr is None:
                hdr = line.strip().split(",")
                continue
            rows.append(dict(zip(hdr, line.strip().split(","))))
    assert len(rows) == 4, rows
    exp = {"2021-06-30": (0.0568, 0.5509), "2021-12-31": (0.0049, 0.4895),
           "2022-06-30": (0.0252, 0.5329), "2022-12-31": (0.1516, 0.4062)}
    for r in rows:
        m, g = exp[r["origin"]]
        assert abs(float(r["model_spearman"]) - m) < 5e-5 and abs(float(r["growth8wk_baseline"]) - g) < 5e-5, r
    out = [["origin", r["origin"], int(r["cohort_n"]), round(float(r["model_spearman"]), 4),
            round(float(r["ci_low"]), 4), round(float(r["ci_high"]), 4),
            round(float(r["growth8wk_baseline"]), 4), round(float(r["dapt_pllr_spearman"]), 4),
            round(float(r["partial_after_growth"]), 4)] for r in rows]
    fc = load_json("esm_ft/esm_rbd_dapt/output/fitness_forecast/fitness_forecast_report.json")
    q = fc["quartiles"]
    for key, lab in (("Q1_low", "Q1_low"), ("Q4_high", "Q4_high")):
        out.append(["quartile", lab, int(q[key]["n"]), round(float(q[key]["expansion_rate"]), 4),
                    "NA", "NA", "NA", "NA", int(q[key]["n_expanded"])])
    out.append(["chi2_q1_vs_q4", "chi2", "NA", round(float(q["chi2_q1_vs_q4"]["chi2"]), 4),
                round(float(q["chi2_q1_vs_q4"]["p"]), 4), "NA", "NA", "NA", "NA"])
    write_csv("figS11_emergence_zero_signal.csv", [
        "Fig S11 (new in v5; the home of the demoted original 2a+2b) - the zero signal of emergence forecasting: per origin + quartile expansion.",
        "SOURCE origins: data/v4_panels/fig2a_emergence_origins.csv (an in-package copy; its header lists the paths of the four r9a emergence_replay.json files;",
        "        this function asserts model_spearman / growth8wk_baseline cell by cell for the 4 origins and fails the build on any mismatch)",
        "SOURCE quartiles: esm_ft/esm_rbd_dapt/output/fitness_forecast/fitness_forecast_report.json",
        "KEY   quartiles.Q1_low.{n,n_expanded,expansion_rate} / quartiles.Q4_high.* / quartiles.chi2_q1_vs_q4.{chi2,p}",
        "COL   extra = n_expanded (quartile rows) or NA; the chi2 row puts chi2 / p in the ci_low / ci_high columns",
        "NOTE  Q2/Q3 were never computed (the artifact stores only the two ends), so the quartile panel draws Q1 and Q4 only; the quartile cut points differ across the four origins,",
        "      and spec v5 §6 requires each to be recomputed -> that is a new experiment, not done this round, so only the 2022-12 origin is drawn (full cohort 552, n=138 per group).",
        "NOTE  this panel is the home of a negative result (the model loses badly to the 8-week growth-rate baseline) after it was withdrawn from the main figures (the companion rule of criterion R0).",
    ], ["kind", "label", "n", "model_or_rate", "ci_low_or_p", "ci_high", "growth8wk", "dapt_pllr",
        "partial_or_n_expanded"], out)


def main():
    for fn in (fig1c, fig2a, fig2b, fig2c, fig2d, fig2e, fig2f, fig3e, fig4a, fig4c, fig4d, fig4e,
               figS18, fig5a, fig5d, fig5e, fig5f, figS11):
        try:
            fn()
        except Exception as e:
            print("!! %s failed: %s" % (fn.__name__, e)); sys.exit(1)

if __name__ == "__main__":
    main()
