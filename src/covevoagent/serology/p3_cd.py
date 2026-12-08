#!/usr/bin/env python
"""G23 P3c/P3d — intermediate-layer & legacy checkpoint-800 representation comparisons.

P3c — intermediate-layer: DAPT model hidden state at layer 32 (vs layer 33 mean-pool).
P3d — legacy checkpoint-800 representation: the earlier backbone encoder's
     layer-33 mean-pool — answers "is the DMS-SFT representation more antigenic?".

Both embed the same 8,050 RBD haplotypes and run the two quantitative
validations (Wilks G12 protocol + Grewar G23-P2 protocol) used in P3a.

Outputs -> output/antigenic_cartography_v2/g23_p3_cd.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from covevoagent import paths

ROOT = paths.repo_root()
from covevoagent.serology.build_antigenic_map import (  # noqa: E402
    load_haplotype_metadata, l2_normalize,
)
from covevoagent.serology.p3_cls import grewar_validation, wilks_validation  # noqa: E402
from covevoagent.models.model import load_mlm_model, load_tokenizer  # noqa: E402

BASE_MODEL = str(paths.esm2_base_dir())
DAPT_ADAPTER = paths.output_dir() / "dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter"
COVEVO_CKPT = (Path(os.environ["COVEVOAGENT_LEGACY_C800_CHECKPOINT"])
                 if "COVEVOAGENT_LEGACY_C800_CHECKPOINT" in os.environ else None)
OUT = paths.output_dir() / "antigenic_cartography_v2"
BATCH = 32


def load_sequences():
    with open(paths.output_dir() / "antigenic_cartography/haplotype_sequences.tsv") as fh:
        seqs = []
        for line in fh:
            _, s = line.rstrip("\n").split("\t", 1)
            seqs.append(s)
    return seqs


@torch.inference_mode()
def embed(model, tokenizer, seqs, layer, device="cuda"):
    """Mean-pool over residue tokens at a given layer."""
    out = np.zeros((len(seqs), 1280), dtype=np.float32)
    for start in range(0, len(seqs), BATCH):
        chunk = seqs[start:start + BATCH]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                       output_hidden_states=True, return_dict=True).hidden_states[layer]
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean = (hidden * mask.unsqueeze(-1)).sum(dim=1) / lengths
        out[start:start + len(chunk)] = mean.float().cpu().numpy()
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer(BASE_MODEL)
    seqs = load_sequences()
    with open(paths.output_dir() / "antigenic_cartography/haplotype_ids.txt") as fh:
        hap_ids = [ln.strip() for ln in fh if ln.strip()]
    meta = load_haplotype_metadata()
    print(f"haplotypes: {len(seqs)}")

    results = {}

    # --- P3c: DAPT layer-32 (intermediate) ---
    from covevoagent.models.model import maybe_load_adapter
    dapt = maybe_load_adapter(load_mlm_model(BASE_MODEL), str(DAPT_ADAPTER), is_trainable=False)
    dapt = dapt.to(device).eval()
    if device == "cuda":
        dapt = dapt.to(torch.bfloat16)
    X32 = embed(dapt, tokenizer, seqs, layer=32, device=device)
    del dapt
    torch.cuda.empty_cache()
    res = {"wilks": wilks_validation(X32, hap_ids, meta, "DAPT L32"),
           "grewar": grewar_validation(X32, hap_ids, meta, "DAPT L32")}
    results["DAPT_layer32"] = res
    print(json.dumps(res, indent=1))

    # --- P3d: legacy checkpoint-800 backbone layer-33 ---
    if COVEVO_CKPT is None or not COVEVO_CKPT.exists():
        raise SystemExit(
            "P3d needs the legacy checkpoint-800 full model; set "
            "COVEVOAGENT_LEGACY_C800_CHECKPOINT to its pytorch_model.bin"
        )
    from peft import get_peft_model, LoraConfig, TaskType
    from covevoagent.models.model import infer_present_suffixes, list_linear_module_names
    state = torch.load(COVEVO_CKPT, map_location="cpu", weights_only=False)
    adapter_state = {k[len("backbone_model."):]: v for k, v in state.items()
                     if k.startswith("backbone_model.")}
    bb = load_mlm_model(BASE_MODEL)
    targets_mod = infer_present_suffixes(list_linear_module_names(bb), ["query", "key", "value", "dense"])
    peft_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
                          task_type=TaskType.FEATURE_EXTRACTION, target_modules=targets_mod)
    bb = get_peft_model(bb, peft_cfg)
    missing, unexpected = bb.load_state_dict(adapter_state, strict=False)
    real_missing = [m for m in missing if not any(t in m for t in targets_mod)]
    print(f"legacy checkpoint-800 backbone loaded (real missing: {len(real_missing)})")
    bb = bb.to(device).eval()
    if device == "cuda":
        bb = bb.to(torch.bfloat16)
    Xv3 = embed(bb, tokenizer, seqs, layer=33, device=device)
    res = {"wilks": wilks_validation(Xv3, hap_ids, meta, "legacy ckpt-800"),
           "grewar": grewar_validation(Xv3, hap_ids, meta, "legacy ckpt-800")}
    results["legacy_ckpt800"] = res
    print(json.dumps(res, indent=1))

    with open(OUT / "g23_p3_cd.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("saved ->", OUT / "g23_p3_cd.json")


if __name__ == "__main__":
    main()
