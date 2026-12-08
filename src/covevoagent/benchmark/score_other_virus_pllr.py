#!/usr/bin/env python
"""Zero-shot raw-ESM2 site PLLR for the other-virus escape DMS.

For each unique (mutant_sequence, seq_index) pair: one masked forward at the
site; PLLR = logp(mut_aa) - logp(wt_aa) — the same site-local protocol as the
SARS-CoV-2 DMS pipeline (src/dms_scoring.score_single_mutation_pllr), batched.

Outputs -> output/other_virus/pllr_{virus}.tsv (pair -> pllr) + timing report.
"""
import csv
import json
import time
from pathlib import Path

import torch
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
PREP = ROOT / "prepared/other_virus"
OUT = ROOT / "output/other_virus"
MODEL = str(paths.esm2_base_dir())
BATCH = 32


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    from covevoagent.models.model import load_tokenizer, load_mlm_model
    tok = load_tokenizer(MODEL)
    model = load_mlm_model(MODEL).to(torch.bfloat16).cuda().eval()
    aa2id = {tok.convert_ids_to_tokens(i): i for i in range(tok.vocab_size)}

    timing = {}
    for virus in ("rabies", "lassa", "h3"):
        t0 = time.time()
        pairs = {}  # (mut_seq, seq_index) -> (wt_aa, mut_aa)
        with open(PREP / f"{virus}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                key = (r["mutant_sequence"], int(r["seq_index"]))
                pairs.setdefault(key, (r["wt_aa"], r["mut_aa"]))
        keys = sorted(pairs)
        if (OUT / f"pllr_{virus}.tsv").exists():
            print(f"{virus}: already scored, skip", flush=True)
            continue
        print(f"{virus}: {len(keys)} unique (mutant, site) pairs; tokenizing...", flush=True)
        # tokenize one by one (mixed sequence lengths break batched
        # return_tensors with padding=False in this transformers version)
        ids = [tok(k[0])["input_ids"] for k in keys]
        pllr = {}
        n = len(keys)
        t_tok = time.time() - t0
        for start in range(0, n, BATCH):
            batch_ids = []
            batch_idx = []
            for j in range(start, min(start + BATCH, n)):
                mut_seq, seq_index = keys[j]
                toks = ids[j]
                if seq_index + 1 >= len(toks) - 1:
                    continue
                masked = toks[:]
                masked[seq_index + 1] = tok.mask_token_id  # +1 for <cls>
                batch_ids.append(masked)
                batch_idx.append(j)
            if not batch_ids:
                continue
            maxlen = max(len(x) for x in batch_ids)
            ids_t = torch.tensor([x + [tok.pad_token_id] * (maxlen - len(x)) for x in batch_ids]).cuda()
            mask_t = (ids_t != tok.pad_token_id).long()
            with torch.no_grad():
                out = model(input_ids=ids_t, attention_mask=mask_t)
                logits = out.logits if hasattr(out, "logits") else out["logits"]
            for b, j in enumerate(batch_idx):
                mut_seq, seq_index = keys[j]
                wt_aa, mut_aa = pairs[keys[j]]
                lp = torch.log_softmax(logits[b, seq_index + 1], dim=-1)
                pllr[(mut_seq, seq_index)] = float(
                    (lp[aa2id[mut_aa]] - lp[aa2id[wt_aa]]).item())
            if (start // BATCH) % 200 == 0:
                print(f"  {virus}: {start}/{n}", flush=True)
        with open(OUT / f"pllr_{virus}.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["mutant_sequence", "seq_index", "pllr"])
            for (mut_seq, si), v in pllr.items():
                w.writerow([mut_seq, si, v])
        dt = time.time() - t0
        timing[virus] = {"n_pairs": len(keys), "tokenize_s": round(t_tok, 1),
                         "total_s": round(dt, 1)}
        print(f"{virus}: DONE in {dt:.0f}s ({len(keys)} pairs)", flush=True)
    (OUT / "pllr_timing.json").write_text(json.dumps(timing, indent=1))
    print("timing:", json.dumps(timing, indent=1))


if __name__ == "__main__":
    main()
