#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2 (part 2) — give the `v4_target_choice` gate a measured pair.

§26 recorded every deviation on this gate as `no_measured_effect` because the escape channel is only
evaluated for the ancestral (Wuhan) target. The v3 head exists for exactly three backgrounds
(Wuhan_Hu_1 / Omicron_BA1 / Omicron_BA2), so the honest question is narrow and answerable:

  * for each origin, does the re-anchored modal background **map onto a trained target** at all?
    (2021-06 Alpha-like and 2021-12 Delta-like do not: the model never saw those backgrounds. The
    2022-06 BA.1-like background does.)
  * where it does, **how many candidate mutations gain an escape score** under the matched target
    versus under the ancestral one, and do those scores differ from the ancestral scores?

That pair — `gains_escape_coverage`, `escape_scores_differ` — is what a planner decision on this gate
can be graded against. Where the background maps to no trained target the gate is **not** testable and
the row says so, rather than leaving a silent blank.

Run:  python measure_target_gate.py
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
from pathlib import Path
from covevoagent import paths

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BG = paths.output_dir() / "prospective/g34_background/background_reference.json"
PRED_GLOB = ("esm_ft/esm_rbd_dapt/output/dms_sft/dms_sft_v3_muteffect_20260624_1529/"
             "eval_v3_independent/dms_sft_v3_predictions_*.tsv")
FREQ = paths.output_dir() / "fitness_forecast/mutation_weekly_frequency.tsv"
RBD_START, RBD_END = 319, 541
ASSAY = "LY_CoV1404_escape"
PRE_WINDOW = {"2021-06": ("2021-04", "2021-06"), "2021-12": ("2021-10", "2021-12"),
              "2022-06": ("2022-04", "2022-06"), "2022-12": ("2022-10", "2022-12")}
RARE = 0.01


def read_ref_rbd() -> str:
    with open(paths.output_dir() / "surveillance_loop/reference_spike.fasta") as fh:
        fh.readline()
        return fh.readline().strip().upper()[RBD_START - 1:RBD_END]


def target_backgrounds() -> dict:
    """Each trained target's own RBD background, from the DMS table's full-width `sequence` column.

    Two wrong turns are recorded here because both produced plausible-looking numbers: comparing the
    origin background to the set of *scored mutations* (which is nearly the background itself, J ~ 0.002
    for every target), and using the `wt_sequence` column (201 aa, so it misaligns against the 223-aa
    window and yields ~0.06 identity for everything). The full-width `sequence` column is the right
    object, and with it the mapping is unambiguous.
    """
    dms = paths.data_dir() / "prepared/dms_v3/dms_v3_train.tsv"
    out = {}
    with open(dms) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out.setdefault(r["target"], r["sequence"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "target_gate_measured.json"))
    args = ap.parse_args()
    bg_doc = json.loads(BG.read_text())
    tgt_bg = target_backgrounds()

    esc = collections.defaultdict(dict)
    for f in glob.glob(str(REPO / PRED_GLOB)):
        with open(f) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["assay_name"] == ASSAY:
                    esc[r["target"]][r["mutation"]] = float(r["score_pred"])

    freq = collections.defaultdict(dict)
    with open(FREQ) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            freq[r["mutation"]][r["week"]] = float(r["frequency"])

    out = {"assay": ASSAY, "trained_targets": sorted(esc),
           "identity_to_trained_backgrounds": {},
           "rule": ("an origin's background maps to a trained target when identity >= 0.95 to that "
                    "target's own DMS background sequence; the matched target is the argmax identity"),
           "origins": {}}
    for origin, o in sorted(bg_doc["origins"].items()):
        if "modal_haplotype" not in o:
            out["origins"][origin] = {"error": o.get("error")}
            continue
        h = o["modal_haplotype"]
        ident = {t: round(sum(1 for a, b in zip(h, s) if a == b) / len(s), 4) for t, s in tgt_bg.items()}
        out["identity_to_trained_backgrounds"][origin] = ident
        matched = max(ident, key=lambda k: ident[k])
        testable = ident[matched] >= 0.95
        lo, hi = PRE_WINDOW[origin]
        cands = [m for m, s in freq.items()
                 if max((v for w, v in s.items() if lo <= w[:7] <= hi), default=0.0) < RARE]
        a_scored = [m for m in cands if m in esc["Wuhan_Hu_1"]]
        m_scored = [m for m in cands if m in esc.get(matched, {})]
        paired = [m for m in a_scored if m in esc.get(matched, {})]
        deltas = [abs(esc[matched][m] - esc["Wuhan_Hu_1"][m]) for m in paired]
        row = {"n_candidates": len(cands), "identity_to_trained": ident,
               "matched_target": matched, "matched_identity": ident[matched], "testable": testable,
               "scored_under_ancestral": len(a_scored), "scored_under_matched": len(m_scored),
               "gains_escape_coverage": len(m_scored) - len(a_scored), "n_paired": len(paired),
               "mean_abs_score_delta_on_paired": round(sum(deltas) / len(deltas), 6) if deltas else None,
               "max_abs_score_delta": round(max(deltas), 6) if deltas else None}
        if not testable:
            row["verdict"] = (f"NOT TESTABLE: best identity {ident[matched]:.3f} to {matched}, below the "
                              "0.95 rule, so no trained target represents this background")
        elif matched == "Wuhan_Hu_1":
            row["verdict"] = ("no switching possible: the origin's background IS the ancestral one, so the "
                              "gate is a no-op here")
        else:
            row["verdict"] = (f"switching to {matched} changes escape coverage by "
                              f"{row['gains_escape_coverage']:+d} mutations and moves paired scores by "
                              f"mean |delta| {row['mean_abs_score_delta_on_paired']}")
        out["origins"][origin] = row
        print(f"{origin}: matched={matched} (identity {ident[matched]:.3f}) testable={testable} "
              f"ancestral={len(a_scored)} matched={len(m_scored)} dCov={row['gains_escape_coverage']:+d} "
              f"mean|dScore|={row['mean_abs_score_delta_on_paired']}")

    switchable = [o for o, r in out["origins"].items()
                  if r.get("testable") and r.get("matched_target") != "Wuhan_Hu_1"]
    testable = [o for o, r in out["origins"].items() if r.get("testable")]
    out["summary"] = {
        "origins_total": len(out["origins"]),
        "origins_testable": testable,
        "origins_where_switching_is_possible": switchable,
        "origins_not_testable": [o for o in out["origins"] if o not in testable],
        "measured_pairs": {o: {"gains_escape_coverage": out["origins"][o]["gains_escape_coverage"],
                               "mean_abs_score_delta_on_paired": out["origins"][o]["mean_abs_score_delta_on_paired"]}
                           for o in testable},
        "verdict": (f"gate measurable at {len(testable)} of {len(out['origins'])} origins, and switching "
                    f"is possible at {len(switchable)} of them (the other testable origins already use the "
                    "ancestral background, so the gate is a no-op there); the trained target set remains "
                    "the bound"),
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["summary"], indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
