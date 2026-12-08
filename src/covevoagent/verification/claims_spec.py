# -*- coding: utf-8 -*-
"""W5 — declared claims: key numbers that carry a load-bearing claim, with the artifact that must contain them.

Each entry is deliberately narrow: it names the artifact the number must come from, so a number that
exists elsewhere in the repository but is the *wrong* number for its sentence still fails. The list is
not exhaustive by design — `verify_docs.py`'s corpus scan covers the wide surface, and this list covers
the claims a reader would check first. Add an entry whenever a number becomes load-bearing.
"""

CLAIMS = [
    {"id": "v3_formal_test_pooled", "artifact": "esm_ft/esm_rbd_dapt/output/dms_sft/dms_sft_v3_muteffect_20260624_1529/eval_checkpoints/checkpoint_comparison.json", "expect_any": [0.8655942321723812, "0.8656"]},
    {"id": "r1c_noprior_escape_ba1", "artifact": "esm_ft/esm_rbd_dapt/output/dms_sft/dms_sft_v3_r1c_noprior/eval_v3_independent/eval_dms_sft_v3.json", "expect_any": [0.2235, 0.22353, 0.223535]},
    {"id": "r1a_prior_positions", "artifact": "esm_ft/esm_rbd_dapt/output/reviewer_response/r1a_site_prior_audit.json", "expect_any": [348, 185, 29051]},
    # artifact name corrected 2026-09-14: the G25 run writes results.json (a list of brief records), not
    # experiment.json — the verifier failed on the path exactly as L2 is designed to
    {"id": "g25_ledger_coverage", "artifact": "Agent/output/real_v2/results.json", "expect_any": [0.998]},
    {"id": "g26_recall_zero", "artifact": "Agent/output/seq_risk/seq_risk_report.json", "expect_any": [0.0]},
    {"id": "g34_background_reanchor", "artifact": "agent/g34_background/background_reference.json", "expect_any": [3, 2, 16, 20]},
    # values corrected 2026-09-14: the spec carried the report's ROUNDED deltas while the artifact stores
    # the unrounded strata values; the verifier caught the mismatch before a reader could
    {"id": "g34_score_delta", "artifact": "agent/g34_background/g34_results.json",
     "expect_any": [-0.3928, 0.1052, -0.3703, -0.0185]},
    {"id": "g35_heldout_delta", "artifact": "agent/g34_background/g35_results.json", "expect_any": [-0.033, -0.0774, 0.0444]},
    {"id": "g29_availability_inflation", "artifact": "agent/prospective_leg/g29_frequency_forecast/g29_forecast.json", "expect_any": [0.1747, 0.169095, 18495667]},
    {"id": "g31_audit_pass_count", "artifact": "agent/info_chain_audit/chain_audit.json", "expect_any": [48]},
    {"id": "g31_pmid_correct", "artifact": "agent/info_chain_audit/fix_pmid.py", "expect_any": [36399443, 36644697]},
    {"id": "g32_ledger_counts", "artifact": "agent/orchestration/decision_ledger.json", "expect_any": [438, 526, 43, 87]},
    {"id": "g32_planner_arm", "artifact": "agent/orchestration/output/planner_arm_live2/planner_arm.json", "expect_any": [12, 9]},
    {"id": "w2_extraction_zero", "artifact": "agent/orchestration/extraction_gate_measured.json", "expect_any": [186, 0]},
    {"id": "w2_target_gate_loss", "artifact": "agent/orchestration/target_gate_measured.json", "expect_any": [-200, -201, 0.009712, 0.009689]},
    {"id": "w1_alarm_calibration", "artifact": "Agent/agentkit/weekly.py", "expect_any": [20, 315, 0.657]},
    {"id": "g33_retrieval_negative", "artifact": "agent/g33_retrieval/g33_results.json", "expect_any": [-0.0905, 0.3087, 0.2518]},
    {"id": "w3_toolset_ab", "artifact": "Agent/output/toolset_ab_live2/toolset_ab.json", "expect_any": [13, 11]},
]
