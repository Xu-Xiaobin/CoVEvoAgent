#!/usr/bin/env python
"""G36 correction step 3 - score the corrected universe in BOTH reference frames with frozen assets.

  ancestral frame : substitution placed on the Wuhan-Hu-1 RBD (what the deployed pipeline does)
  background frame: substitution placed on the era's modal RBD haplotype (G36 arm B)

Models: the frozen DAPT adapter and the raw ESM2-650M backbone (masked-marginal PLLR). A background
pair is skipped when the background already carries the mutant residue (not a substitution there).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from covevoagent import paths

REPO = paths.repo_root()
ROOT = REPO / "esm_ft/esm_rbd_dapt"
HERE = Path(__file__).resolve().parent
RBD_START = 319
DELETED = {483}          # the era's dominant deletion, explicit in the corrected frame


def wuhan_rbd() -> str:
    for line in open(ROOT / "prepared/full_seqid_aligned/rbd_train.drop56.tsv"):
        if line.startswith("EPI_ISL_402124"):
            return line.split("\t")[1].strip()
    raise SystemExit("reference not found")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "corrected_scores.tsv"))
    args = ap.parse_args()

    import torch
    from covevoagent.models.dms_scoring import MutationSpec, score_single_mutation_pllr
    from covevoagent.models.model import maybe_load_adapter, load_mlm_model, load_tokenizer
    from covevoagent.surveillance.score_mutations import BASE_MODEL, DAPT_ADAPTER

    bg_doc = json.loads((paths.output_dir() / "prospective/prospective_leg/g36_contemporaneous/arm_b_background/"
                         "background_b.json").read_text())
    bg = bg_doc["origins"]["2025-12"]["modal_haplotype"]
    ref = wuhan_rbd()

    def idx(map_deleted: set[int], pos: int) -> int | None:
        """index in a 319..541 frame that omits `map_deleted`"""
        if pos in map_deleted:
            return None
        i = pos - RBD_START
        for d in map_deleted:
            if d < pos:
                i -= 1
        return i

    cands = list(csv.DictReader(open(HERE / "to_score.tsv"), delimiter="\t"))
    print(f"candidates {len(cands)} | background {len(bg)} aa | reference {len(ref)} aa")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    tok = load_tokenizer(BASE_MODEL)
    models = {"dapt": maybe_load_adapter(load_mlm_model(BASE_MODEL), str(DAPT_ADAPTER), is_trainable=False).to(device).eval(),
              "raw": load_mlm_model(BASE_MODEL).to(device).eval()}
    if device == "cuda":
        models = {k: v.to(torch.bfloat16) for k, v in models.items()}

    rows, pairs, skipped, t0 = [], 0, 0, time.time()
    for c in cands:
        pos, wt, mut = int(c["position"]), c["wt_aa"], c["mut_aa"]
        rec = {"mutation": c["mutation"], "position": pos, "wt_aa": wt, "mut_aa": mut}
        # ---- ancestral frame ----
        ia = idx(set(), pos)
        if ia is None or not (0 <= ia < len(ref)):
            rec.update({"anc_skip": 1}); ia = None
        else:
            seq = ref[:ia] + mut + ref[ia + 1:]
            rec["anc_bg_aa"] = ref[ia]
            for name, m in models.items():
                rec[f"anc_{name}_pllr"] = round(score_single_mutation_pllr(
                    m, tok, seq, MutationSpec(wt_aa=ref[ia], position_1based=ia + 1, mut_aa=mut), device), 6)
        # ---- background frame (arm B) ----
        ib = idx(DELETED, pos)
        if ib is None or not (0 <= ib < len(bg)):
            rec.update({"bg_skip": 1, "bg_reason": "position deleted in the background"}); skipped += 1
        elif bg[ib] == mut:
            rec.update({"bg_skip": 1, "bg_reason": "background already carries the mutant residue"}); skipped += 1
        else:
            seq = bg[:ib] + mut + bg[ib + 1:]
            rec["bg_bg_aa"] = bg[ib]
            rec["reanchored"] = int(bg[ib] != wt)
            for name, m in models.items():
                # convention B: the change measured from the residue the background actually carries
                rec[f"bg_{name}_pllr"] = round(score_single_mutation_pllr(
                    m, tok, seq, MutationSpec(wt_aa=bg[ib], position_1based=ib + 1, mut_aa=mut), device), 6)
                # convention A (G34 A1): the named ancestral substitution read out in this context
                if bg[ib] != wt:
                    rec[f"bg_{name}_pllr_ancwt"] = round(score_single_mutation_pllr(
                        m, tok, seq, MutationSpec(wt_aa=wt, position_1based=ib + 1, mut_aa=mut), device), 6)
            pairs += 1
        rows.append(rec)
        if args.smoke and len(rows) >= args.smoke:
            dt = time.time() - t0
            print(f"SMOKE {len(rows)} candidates in {dt:.1f}s -> {dt/len(rows):.3f}s/candidate; "
                  f"full run ≈ {dt/len(rows)*len(cands)/60:.1f} min")
            for r in rows[:3]:
                print("  ", r)
            return 0

    keys = sorted({k for r in rows for k in r})
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    meta = {"n_candidates": len(rows), "n_background_pairs": pairs, "n_background_skipped": skipped,
            "skip_fraction": round(skipped / max(len(rows), 1), 4),
            "background_sha256": bg_doc["origins"]["2025-12"]["modal_haplotype_sha256"],
            "deleted_positions_in_background": sorted(DELETED),
            "seconds": round(time.time() - t0, 1),
            "models": {"dapt": str(DAPT_ADAPTER), "raw": BASE_MODEL}}
    (HERE / "corrected_scores_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
