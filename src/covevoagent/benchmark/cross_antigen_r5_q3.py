#!/usr/bin/env python
"""G45 R5 Q3 — reagent axis across antigens (MAP homolog escape).

Operationalisation (fixed before the numbers were computed): the MAP table's rows are
homolog BACKBONES, not mutations, so "zero-shot PLLR vs escape" is implemented as the
model's mean masked-marginal log-probability of each homolog's OWN residue at the six
scanned alignment columns (a naturalness score computed exactly where the scan lives),
correlated across the 47 homologs with that homolog's escape fraction, split into the
`NA` (polyclonal/serum-like) class and named mAbs.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from covevoagent import paths

ROOT = paths.repo_root() / "src/covevoagent"
OV = Path((str(paths.data_dir() / "benchmark") + '/sarbecovirus'))
SCORED = ROOT / "output/g46_r5_sarbeco/pllr_sarbeco.tsv"
OUT = ROOT / "output/g46_r5_sarbeco/q3_map.json"
BASE = str(paths.esm2_base_dir())
DAPT = ROOT / "output/dapt/full_seqid_aligned_drop56_bs32_gc1_eff128_20260601_0924/best_adapter"


def readfa(p):
    seqs, name, buf = {}, None, []
    for line in open(p):
        line = line.rstrip("\n")
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(buf)
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])


def pool_boot(x, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    v = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        v.append(spearman(np.asarray(x)[i], np.asarray(y)[i]))
    v = np.array([t for t in v if np.isfinite(t)])
    return (round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4),
            round(float((v <= 0).mean()), 4)) if len(v) else (None, None, None)


def main():
    aln = readfa(OV / "map_RBD_aa_aligned.fasta")
    anc = readfa(OV / "asr_ancestors_unique.fasta")
    ref = aln["SARS-CoV-2"]
    col_of, i = {}, 0
    for c, ch in enumerate(ref):
        if ch != "-":
            col_of[i] = c
            i += 1
    positions = [455, 486, 493, 494, 498, 501]          # SARS-CoV-2 RBD numbering
    cols = [col_of[p - 331] for p in positions]

    esc = defaultdict(dict)
    expr = {}
    for r in csv.DictReader(open(OV / "map_escape_scores_homologs.csv")):
        if r["escape_frac"] in ("", "NA"):
            continue
        esc[r["target"]][r["antibody"]] = float(r["escape_frac"])
        if r["expression"] not in ("", "NA"):
            expr[r["target"]] = float(r["expression"])

    import sys
    from covevoagent.models.model import load_tokenizer, load_mlm_model, maybe_load_adapter
    tok = load_tokenizer(BASE)
    aa2id = {tok.convert_ids_to_tokens(k): k for k in range(tok.vocab_size)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m_raw = load_mlm_model(BASE).to(torch.bfloat16).to(device).eval()
    m_dapt = maybe_load_adapter(load_mlm_model(BASE), str(DAPT), is_trainable=False)\
        .to(torch.bfloat16).to(device).eval()

    names = [t for t in esc if t in aln or t in anc]
    seqs = [aln.get(t) or anc[t] for t in names]
    logp = {n: [] for n in names}
    for t, s in zip(names, seqs):
        us = s.replace("-", "")
        idxs = []
        for c in cols:
            j = sum(1 for ch in s[:c] if ch != "-")
            if j < len(us):
                idxs.append((j + 1, us[j]))
        ids = tok(s)["input_ids"] if "-" not in s else tok(us)["input_ids"]
        ids_t = torch.tensor([ids], device=device)
        for mname, model in (("raw", m_raw), ("dapt", m_dapt)):
            vals = []
            for p, own in idxs:
                masked = ids_t.clone()
                masked[0, p] = tok.mask_token_id
                with torch.no_grad():
                    o = model(input_ids=masked)
                    lp = torch.log_softmax((o.logits if hasattr(o, "logits") else o["logits"]).float(), -1)
                vals.append(float(lp[0, p, aa2id[own]]))
            logp[t].append((mname, float(np.mean(vals)), len(vals)))
    scores = {t: {m: v for m, v, _ in logp[t]} for t in names}

    res = {"n_homologs": len(names), "positions": positions,
           "note": "naturalness = mean masked-marginal logp of the homolog's own residue at the six scanned columns"}
    for cls, keys in (("NA_serum_like", ["NA"]),
                      ("named_mAb", sorted({k for t in esc for k in esc[t] if k != "NA"}))):
        xs_raw, xs_dapt, ys = [], [], []
        for t in names:
            for k in keys:
                if k in esc[t]:
                    xs_raw.append(scores[t]["raw"]); xs_dapt.append(scores[t]["dapt"])
                    ys.append(esc[t][k])
        if len(ys) < 6:
            res[cls] = {"n": len(ys)}
            continue
        lo, hi, ple0 = pool_boot(xs_raw, ys)
        res[cls] = {"n_pairs": len(ys), "n_homologs": len({t for t in names}),
                    "rho_raw": round(spearman(xs_raw, ys), 4), "ci_raw": [lo, hi],
                    "p_le0_raw": ple0, "rho_dapt": round(spearman(xs_dapt, ys), 4),
                    "targets": sorted(keys)[:12]}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
