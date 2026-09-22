# -*- coding: utf-8 -*-
"""G32 (audit half) — the surveillance loop's decision registry.

Every gate the G16 ingest applies is currently a literal in code, and no record
says which gate fired on which sequence, why, or with what consequence. This
registry declares each gate once, with its **hard-coded default**, the
**alternative actions** a planner could choose, and the **evidence** field that
justifies a change. `decision_ledger.py` executes the registry over a batch and
writes one ledger row per decision, then cross-checks the totals against the
loop's own `qc_report.json`.

Reading rule (reported, not hidden): the defaults below reproduce the deployed
loop exactly. A planner may deviate only by naming one of `alternatives`, and the
deviation is recorded with its reason, so the deterministic path stays the
reference and every departure is auditable.
"""

R_DEFAULT = "default-gate"
R_PLANNER = "planner-choice"

GATES = [
    {
        "gate": "empty_sequence",
        "default_action": "drop",
        "threshold": "len(normalized_sequence) == 0",
        # FIXED 2026-09-14 (caught by the planner arm's validator): this was the only gate declaring
        # an EMPTY alternatives list, so no plan could ever be valid for it — the registry was
        # inconsistent with itself, not the planner. Every gate now declares at least its default.
        "alternatives": ["drop"],
        "evidence": "-",
        "note": "no information to score; no alternative is defensible",
    },
    {
        "gate": "high_ambiguity",
        "default_action": "drop",
        "threshold": "X-fraction > 0.10 (X_MAX)",
        "alternatives": ["drop", "recover_if_valid"],
        "evidence": "ambiguity_fraction, canonical_length, n_differences_vs_reference",
        "note": ("the gate is a single global constant; a planner could recover a record whose RBD window "
                 "is nonetheless canonical and <= 40 differences from the reference (G26's validity bound). "
                 "Any recovery MUST pass that bound or it is not counted."),
    },
    {
        "gate": "too_short",
        "default_action": "drop",
        "threshold": "len(sequence) < 541 (RBD_END)",
        "alternatives": ["drop"],
        "evidence": "sequence_length",
        "note": "cannot contain the RBD window; unrecoverable by construction",
    },
    {
        "gate": "non_human_host",
        "default_action": "drop",
        "threshold": "host not in {human, homo sapiens, human host}",
        "alternatives": ["drop"],
        "evidence": "host",
        "note": "scope decision for a human-surveillance tool, not a data-quality call",
    },
    {
        "gate": "missing_date",
        "default_action": "drop",
        "threshold": "sample_collection_date empty",
        "alternatives": ["drop"],
        "evidence": "sample_collection_date",
        "note": "needed for the time split; without it the record cannot be placed",
    },
    {
        "gate": "rbd_extraction",
        "default_action": "drop",
        "threshold": "extraction_status != ok or mapping_complete == False (hybrid: simple_slice -> pairwise_aligned)",
        "alternatives": ["drop", "fallback_pairwise_aligned", "accept_partial_with_flag"],
        "evidence": "extraction_method, failure_reason, mapping_complete, n_differences_vs_reference",
        "note": ("the loop already falls back from simple_slice to pairwise_aligned inside extract_rbd; the "
                 "remaining decision is what to do when BOTH fail (mapping_incomplete). The deployed loop drops "
                 "silently; a planner could fall back further or accept a flagged partial."),
    },
    {
        "gate": "v4_target_choice",
        "default_action": "v3_heads",
        "threshold": ("the batch declares no trained v4 target (--escape-channel v3, the default); "
                      "v4 requires an explicit v4:<target> with target in "
                      "Wuhan_Hu_1/Omicron_BA1/Omicron_BA2"),
        "alternatives": ["v3_heads", "v4_stageC_escape_head"],
        "evidence": "escape_channel.json (channel, target, source), scores.tsv columns, risk_rank.json",
        "note": ("CLOSED 2026-09-16 (G37 item 4): the channel is now a DECLARED property of the batch "
                 "rather than a side effect of a flag. `score` records it to escape_channel.json, refuses "
                 "to append a second channel into one scores.tsv, and `rank` must declare the same channel "
                 "or it errors instead of substituting the other one. Batches declaring different targets "
                 "are not comparable on this channel, and the report says so. Probes: "
                 "agent/g37_policies/verify_policies.py."),
    },
]

CONTEXT = {
    "measured_drop_spread": {
        "high_ambiguity_per_1500": {"w2021H2a": 438, "w2022H1a": 526, "w2022H2a": 43, "w2023H1a": 87},
        "rbd_extraction_failures_per_1500": {"w2021H2a": 30, "w2022H1a": 42, "w2022H2a": 77, "w2023H1a": 37},
        "reading": "the same gate discards 10x more sequences in one 3-month window than in another, and "
                   "nothing upstream can act on the difference",
    },
    "reporting_layer_blind_spot": ("BatchStore.batch_summary reads only risk_rank.json's batch block, so no "
                                   "briefing could mention the QC loss; fixed in this phase by a qc_report "
                                   "source plus an ingest_qc tool."),
}
