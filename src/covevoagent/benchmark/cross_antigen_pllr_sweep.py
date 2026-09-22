#!/usr/bin/env python
"""G45 R1-R5 — position-grouped site PLLR for arbitrary backbones.

One masked forward per (backbone_id, position): all single-substitution rows at a
position share the forward. For single substitutions this is mathematically
identical to masking each row's own mutant sequence (the two differ only at the
masked position itself) and is ~19x cheaper.

Input TSV (header required), one row per single substitution:
  dataset, group, backbone_id, backbone_sequence, position, wt_aa, mut_aa [, labels...]
  position is 1-based in backbone_sequence (ESM tokeniser id 0 = <cls>).

Models: raw ESM2-650M (always), RBD-DAPT LoRA adapter, full-Spike LoRA adapter.
Output: TSV with the input columns plus pllr_<model> columns, resumable.
"""
import argparse
import csv
import json
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import torch
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
BASE_MODEL = str(paths.esm2_base_dir())
DAPT_ADAPTER = ROOT / "output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter"
SPIKE_ADAPTER = ROOT / "output/spike_full_windows/checkpoint-8000"
AA20 = "ACDEFGHIKLMNPQRSTVWY"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="prepared TSV")
    ap.add_argument("--output", required=True)
    ap.add_argument("--models", default="raw,dapt", help="comma list from raw,dapt,spike")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit-groups", type=int, default=0, help="smoke: first N positions")
    return ap.parse_args()


def read_rows(path):
    rows = []
    with open(path) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        fields = rd.fieldnames
        for i, r in enumerate(rd):
            rows.append(r)
    return fields, rows


def main():
    args = parse_args()
    from covevoagent.models.model import load_tokenizer, load_mlm_model, maybe_load_adapter

    fields, rows = read_rows(args.input)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = load_tokenizer(BASE_MODEL)
    aa2id = {tok.convert_ids_to_tokens(i): i for i in range(tok.vocab_size)}
    for aa in AA20:
        assert aa in aa2id, aa

    # validate
    kept, dropped = [], defaultdict(int)
    for r in rows:
        seq = r["backbone_sequence"]
        p = int(r["position"])
        if not (1 <= p <= len(seq)):
            dropped["position_out_of_range"] += 1
            continue
        if seq[p - 1] != r["wt_aa"]:
            dropped["wt_mismatch"] += 1
            continue
        if r["mut_aa"] not in AA20:
            dropped["non_canonical_mut"] += 1
            continue
        kept.append(r)
    print(f"[data] rows={len(rows)} kept={len(kept)} dropped={dict(dropped)}", flush=True)

    # group
    groups = OrderedDict()
    for idx, r in enumerate(kept):
        key = (r["backbone_id"], int(r["position"]))
        groups.setdefault(key, []).append(idx)
    keys = list(groups)
    if args.limit_groups:
        keys = keys[: args.limit_groups]
    print(f"[data] unique (backbone,position) groups={len(groups)} scoring={len(keys)}", flush=True)

    # cache of backbone token ids
    seq_cache = {}
    for r in kept:
        seq_cache.setdefault(r["backbone_id"], r["backbone_sequence"])

    loaders = {"raw": None, "dapt": str(DAPT_ADAPTER), "spike": str(SPIKE_ADAPTER)}
    loaded = {}
    for name in models:
        model = load_mlm_model(BASE_MODEL)
        if loaders[name]:
            model = maybe_load_adapter(model, loaders[name], is_trainable=False)
        model = model.to(torch.bfloat16).to(device).eval()
        loaded[name] = model
        print(f"[model] {name} ready ({loaders[name] or 'no adapter'})", flush=True)

    out = {name: {} for name in models}   # name -> (rowidx) -> pllr
    n_done = 0
    t0 = time.time()
    for start in range(0, len(keys), args.batch):
        batch_keys = keys[start:start + args.batch]
        seqs, mask_pos = [], []
        for bid, p in batch_keys:
            seqs.append(seq_cache[bid])
            mask_pos.append(p)
        enc = [tok(s)["input_ids"] for s in seqs]
        maxlen = max(len(x) for x in enc)
        ids = torch.tensor([x + [tok.pad_token_id] * (maxlen - len(x)) for x in enc], device=device)
        att = (ids != tok.pad_token_id).long()
        masked = ids.clone()
        for j, p in enumerate(mask_pos):
            masked[j, p] = tok.mask_token_id
        with torch.no_grad():
            for name, model in loaded.items():
                o = model(input_ids=masked, attention_mask=att)
                logits = o.logits if hasattr(o, "logits") else o["logits"]
                lp = torch.log_softmax(logits.float(), dim=-1)
                for j, key in enumerate(batch_keys):
                    p = mask_pos[j]
                    row_lp = lp[j, p]
                    for ridx in groups[key]:
                        r = kept[ridx]
                        out[name][ridx] = float(row_lp[aa2id[r["mut_aa"]]] - row_lp[aa2id[r["wt_aa"]]])
        n_done += len(batch_keys)
        if (start // args.batch) % 25 == 0:
            dt = time.time() - t0
            print(f"  {n_done}/{len(keys)} positions  {dt:.0f}s  ({dt/max(n_done,1)*1000:.0f} ms/pos)", flush=True)

    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(fields + [f"pllr_{m}" for m in models])
        for idx, r in enumerate(kept):
            w.writerow([r[f] for f in fields] + [out[m].get(idx, "") for m in models])
    meta = {"input": args.input, "output": str(outp), "models": models,
            "rows_in": len(rows), "rows_scored": len(kept), "dropped": dict(dropped),
            "groups_total": len(groups), "groups_scored": len(keys),
            "seconds": round(time.time() - t0, 1), "device": device,
            "dapt_adapter": str(DAPT_ADAPTER), "spike_adapter": str(SPIKE_ADAPTER)}
    outp.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print("[done]", json.dumps(meta, indent=1), flush=True)


if __name__ == "__main__":
    main()
