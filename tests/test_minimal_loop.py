import csv
import json


def test_rank_scores_emits_reporting_fields(tmp_path):
    from covevoagent.surveillance.minimal_loop import rank_scores

    manifest = tmp_path / "batch_manifest.tsv"
    manifest.write_text(
        "sequence_id\tcollection_date\tmutations\n"
        "s1\t2026-01-01\tN501Y;E484K\n"
        "s2\t2026-01-02\tN501Y\n",
        encoding="utf-8",
    )
    scores = [
        {
            "mutation": "N501Y",
            "position": "501",
            "wt_aa": "N",
            "mut_aa": "Y",
            "raw_pllr": "-0.1",
            "dapt_pllr": "-1.5",
            "v3_ACE2_binding": "0.7",
            "v3_RBD_expression": "0.7",
            "v3_LY_CoV1404_escape": "0.02",
        },
        {
            "mutation": "E484K",
            "position": "484",
            "wt_aa": "E",
            "mut_aa": "K",
            "raw_pllr": "0.0",
            "dapt_pllr": "-2.6",
            "v3_ACE2_binding": "0.6",
            "v3_RBD_expression": "0.6",
            "v3_LY_CoV1404_escape": "-0.01",
        },
    ]
    result = rank_scores(scores, manifest)
    assert result["batch"]["n_sequences"] == 2
    assert result["batch"]["minimal_loop"] is True
    assert len(result["all_mutations"]) == 2
    row = result["all_mutations"][0]
    for key in ("risk_z", "z_binding", "z_expression", "z_escape", "batch_count", "flag_fitness"):
        assert key in row
    assert result["top_fitness"]
