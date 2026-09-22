#!/usr/bin/env python
"""P0-3 — ProteinGym substitution zero-shot rows for raw-ESM2 and DAPT PLLR.

SARS-CoV-2 assays in DMS_ProteinGym_substitutions/:
  SPIKE_SARS2_Starr_2020_binding     (RBD, ACE2 binding, 3802 rows)
  SPIKE_SARS2_Starr_2020_expression  (RBD expression, 3798 rows)
  R1AB_SARS2_Flynn_2022              (Mpro nsp5, 5725 rows, off-domain probe)

Protocol: ProteinGym masked-marginal convention — mask the mutated position in
the row's own mutated sequence, PLLR = logp(mut_aa) - logp(wt_aa); identical to
the pipeline's score_single_mutation_pllr / score_other_virus_pllr.py usage.
Raw ESM2-650M and the canonical DAPT adapter (full_seqid_aligned_drop56…/
best_adapter) are scored; no SFT model is used (zero-shot w.r.t. DMS labels).

Resumable per-row cache. Outputs -> output/p0_short_tasks/proteingym/
score_{binding,expression,mpro}.tsv + timing.json

--limit N    smoke mode: score only the first N uncached rows of the first assay.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
PG = Path((str(paths.data_dir() / "benchmark") + '/proteingym/DMS_ProteinGym_substitutions'))
OUT = ROOT / "output/p0_short_tasks/proteingym"
BASE_MODEL = str(paths.esm2_base_dir())
DAPT_ADAPTER = ROOT / "output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter"
BATCH = 64

ASSAYS = [
    ("binding", "SPIKE_SARS2_Starr_2020_binding.csv"),
    ("expression", "SPIKE_SARS2_Starr_2020_expression.csv"),
    ("mpro", "R1AB_SARS2_Flynn_2022.csv"),
]


def parse_mutant(label):
    """'N331C' -> (331, 'N', 'C'); returns None for non-single substitutions."""
    if len(label) < 2 or not label[1:-1].isdigit():
        return None
    return int(label[1:-1]), label[0], label[-1]


def load_rows(assay_name):
    fname = dict(ASSAYS)[assay_name]
    rows, dropped = [], 0
    with open(PG / fname) as fh:
        for r in csv.DictReader(fh):
            m = parse_mutant(r["mutant"])
            if m is None or m[2] not in "ACDEFGHIKLMNPQRSTVWY":
                dropped += 1
                continue
            pos, wt_aa, mut_aa = m
            seq = r["mutated_sequence"]
            if pos - 1 >= len(seq) or seq[pos - 1] != mut_aa:
                dropped += 1  # label/sequence inconsistency
                continue
            rows.append({"mutant": r["mutant"], "pos": pos, "wt_aa": wt_aa,
                         "mut_aa": mut_aa, "seq": seq,
                         "dms": float(r["DMS_score"])})
    return rows, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N uncached rows of first assay")
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    from covevoagent.models.model import load_tokenizer, load_mlm_model, maybe_load_adapter

    tok = load_tokenizer(BASE_MODEL)
    aa2id = {tok.convert_ids_to_tokens(i): i for i in range(tok.vocab_size)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw_model = load_mlm_model(BASE_MODEL).to(torch.bfloat16).to(device).eval()
    dapt_model = maybe_load_adapter(load_mlm_model(BASE_MODEL), str(DAPT_ADAPTER),
                                    is_trainable=False).to(torch.bfloat16).to(device).eval()
    if args.limit:
        print(f"SMOKE MODE: limit={args.limit} (first assay only)", flush=True)

    timing = {}
    for assay_name, _fname in ASSAYS:
        if args.limit and assay_name != "binding":
            continue
        t0 = time.time()
        out_file = OUT / f"score_{assay_name}.tsv"
        done = set()
        if out_file.exists():
            with open(out_file) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    done.add(r["mutant"])
        rows, dropped = load_rows(assay_name)
        todo = [r for r in rows if r["mutant"] not in done]
        if args.limit:
            todo = todo[: args.limit]
        print(f"{assay_name}: {len(rows)} rows ({dropped} dropped), "
              f"{len(done)} cached, {len(todo)} to score", flush=True)
        if not todo:
            continue

        ids = [tok(r["seq"])["input_ids"] for r in todo]
        results = []
        n = len(todo)
        for start in range(0, n, args.batch):
            batch = todo[start:start + args.batch]
            batch_ids = [ids[start + j] for j in range(len(batch))]
            maxlen = max(len(x) for x in batch_ids)
            ids_t = torch.tensor(
                [x + [tok.pad_token_id] * (maxlen - len(x)) for x in batch_ids],
                device=device)
            mask_t = (ids_t != tok.pad_token_id).long()
            masked = ids_t.clone()
            for j, r in enumerate(batch):
                masked[j, r["pos"]] = tok.mask_token_id  # pos is 1-based; id 0 = <cls>
            with torch.no_grad():
                raw_out = raw_model(input_ids=masked, attention_mask=mask_t)
                raw_logits = raw_out.logits if hasattr(raw_out, "logits") else raw_out["logits"]
                dapt_out = dapt_model(input_ids=masked, attention_mask=mask_t)
                dapt_logits = dapt_out.logits if hasattr(dapt_out, "logits") else dapt_out["logits"]
            raw_lp = torch.log_softmax(raw_logits, dim=-1)
            dapt_lp = torch.log_softmax(dapt_logits, dim=-1)
            for j, r in enumerate(batch):
                results.append((r["mutant"],
                                float((raw_lp[j, r["pos"], aa2id[r["mut_aa"]]]
                                       - raw_lp[j, r["pos"], aa2id[r["wt_aa"]]]).item()),
                                float((dapt_lp[j, r["pos"], aa2id[r["mut_aa"]]]
                                       - dapt_lp[j, r["pos"], aa2id[r["wt_aa"]]]).item())))
            if (start // args.batch) % 50 == 0:
                print(f"  {assay_name}: {start + len(batch)}/{n} "
                      f"({(time.time() - t0) / (start + len(batch)) * 1000:.0f} ms/row)", flush=True)
        with open(out_file, "a" if done else "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            if not done:
                w.writerow(["mutant", "raw_pllr", "dapt_pllr"])
            w.writerows(results)
        dt = time.time() - t0
        timing[assay_name] = {"n_rows": len(rows), "n_scored": len(todo),
                              "dropped": dropped, "total_s": round(dt, 1)}
        print(f"{assay_name}: DONE in {dt:.0f}s", flush=True)
        if args.limit:
            break

    (OUT / "timing.json").write_text(json.dumps(timing, indent=1))
    print("timing:", json.dumps(timing, indent=1))


if __name__ == "__main__":
    main()
