#!/usr/bin/env python
"""G36 arm B step 1 - freeze the modal background haplotype(s) and the paired candidate list.

Rule (PROTOCOL_B.md §3, fixed before scoring): modal RBD haplotype over the sequences collected in the
three months ending at the origin, on the common 222-residue frame (positions 319-540), ties broken
lexicographically. Writes background_b.json + MANIFEST_B.sha256 and prints the input-side facts.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
from covevoagent import paths

REPO = paths.repo_root()
HERE = Path(__file__).resolve().parent
MANIFEST = paths.output_dir() / "prospective/prospective_leg/full_export/g16/batch_manifest.tsv"
UNIVERSE = paths.output_dir() / "prospective/prospective_leg/g36_contemporaneous/g36_universe.json"
FRAME = 222          # positions 319..540
ORIGINS = {"2025-12": ("2025-10-01", "2025-12-31"), "2025-09": ("2025-07-01", "2025-09-30")}
WUHAN = None


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def wuhan_rbd() -> str:
    with open(paths.data_dir() / "prepared/full_seqid_aligned/rbd_train.drop56.tsv") as fh:
        for line in fh:
            if line.startswith("EPI_ISL_402124"):
                return line.split("\t")[1].strip()
    raise SystemExit("reference row not found")


def main() -> int:
    global WUHAN
    WUHAN = wuhan_rbd()
    uni = json.loads(UNIVERSE.read_text())
    cands = [{"mutation": c["mutation"], "position": int(c["mutation"][1:-1]),
              "wt_aa": c["mutation"][0], "mut_aa": c["mutation"][-1],
              "dapt_pllr": c["dapt_pllr"], "raw_pllr": c["raw_pllr"],
              "freq_w1": c["freq_w1"], "freq_w2": c["freq_w2"], "gain": c["gain"],
              "block_id": c["block_id"], "rare": c["mutation"] in set(uni["rare_cohort"])}
             for c in uni["candidates"]]

    df = pd.read_csv(MANIFEST, sep="\t", dtype=str, usecols=["collection_date", "rbd_sequence"])
    df["d"] = pd.to_datetime(df["collection_date"]).dt.date

    out = {"rule": "modal RBD haplotype over the three months ending at the origin, common 222-residue frame "
                   "(spike 319-540), ties broken lexicographically (PROTOCOL_B.md §3)",
           "frame": {"start_1based": 319, "end_1based": 540, "length": FRAME},
           "wuhan_rbd_len": len(WUHAN), "origins": {}}

    for origin, (lo, hi) in ORIGINS.items():
        sub = df[(df.d >= date.fromisoformat(lo)) & (df.d <= date.fromisoformat(hi))]
        strings = [s[:FRAME] for s in sub["rbd_sequence"] if len(s) >= FRAME]
        modal = Counter(strings)
        top = sorted(modal.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        best = top[0][0]
        displaced = [319 + i for i, (a, b) in enumerate(zip(best, WUHAN[:FRAME])) if a != b]
        out["origins"][origin] = {
            "window": [lo, hi], "n_sequences": int(len(sub)), "n_usable": len(strings),
            "n_distinct_haplotypes": len(modal), "modal_share": round(top[0][1] / max(len(strings), 1), 6),
            "runner_up_shares": [round(c / max(len(strings), 1), 6) for _s, c in top[1:]],
            "modal_haplotype": best, "modal_haplotype_sha256": hashlib.sha256(best.encode()).hexdigest(),
            "displaced_positions_vs_wuhan": displaced, "n_displaced": len(displaced),
            "residue_mismatch_fraction": round(len(displaced) / FRAME, 4),
        }

    # position guard: exclude universe positions outside the frame (PROTOCOL_B §3)
    in_frame = [c for c in cands if c["position"] <= 540]
    excluded = [c["mutation"] for c in cands if c["position"] > 540]
    bg = out["origins"]["2025-12"]["modal_haplotype"]
    skipped = [c["mutation"] for c in in_frame if bg[c["position"] - 319] == c["mut_aa"]]
    out["candidates"] = {"n_universe": len(cands), "n_in_frame": len(in_frame),
                         "excluded_positions_gt_540": excluded,
                         "n_skipped_background_already_mutant": len(skipped),
                         "skipped": skipped,
                         "skip_fraction": round(len(skipped) / max(len(in_frame), 1), 4)}
    out["inputs"] = {str(p.relative_to(REPO)): sha256_of(p) for p in (MANIFEST, UNIVERSE)}
    (HERE / "background_b.json").write_text(json.dumps(out, indent=1) + "\n")

    lines = [f"{v}  {k}" for k, v in out["inputs"].items()]
    lines.append(f"{sha256_of(HERE / 'PROTOCOL_B.md')}  agent/prospective_leg/g36_contemporaneous/"
                 f"arm_b_background/PROTOCOL_B.md")
    lines.append(f"{sha256_of(HERE / 'build_background_b.py')}  agent/prospective_leg/g36_contemporaneous/"
                 f"arm_b_background/build_background_b.py")
    (HERE / "MANIFEST_B.sha256").write_text("\n".join(lines) + "\n")

    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "modal_haplotype"}
                      for k, v in out["origins"].items()}, indent=1))
    print(json.dumps(out["candidates"], indent=1)[:600])
    (HERE / "candidates_b.tsv").write_text(
        "mutation\tposition\twt_aa\tmut_aa\tbg_aa_at_position\treanchored\tdapt_pllr\traw_pllr\tfreq_w1\tfreq_w2\tgain\tblock_id\trare\n"
        + "\n".join("\t".join(str(x) for x in (c["mutation"], c["position"], c["wt_aa"], c["mut_aa"],
                                               bg[c["position"] - 319],
                                               int(bg[c["position"] - 319] != c["wt_aa"]),
                                               c["dapt_pllr"], c["raw_pllr"], c["freq_w1"],
                                               c["freq_w2"], c["gain"], c["block_id"], int(c["rare"])))
                    for c in in_frame) + "\n")
    print(f"wrote background_b.json + candidates_b.tsv ({len(in_frame)} candidates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
