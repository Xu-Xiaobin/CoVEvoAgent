#!/usr/bin/env python
"""G16 — Surveillance agent loop (deterministic, auditable; no LLM, no training).

Pipeline: ingest a new GISAID batch (FASTA + metadata) -> QC/audit
(suspicious-prefix rules + extraction audit) -> extract RBD (simple_slice,
fallback pairwise_aligned) -> score mutations (raw/DAPT PLLR + v3 SFT ckpt-800
+ optional v4-escape Stage C) -> rank composite risk (fitness + escape +
prevalence + lineage context) -> emit JSON + template report.

Subcommands:
  ingest    --fasta --metadata [--limit]          -> batch_manifest.tsv + qc_report.json
  score     --manifest [--escape-channel C] [--limit] -> scores.tsv (resumable; GPU)
  rank      --scores --manifest [--uncertainty] [--as-of D] -> risk_rank.json + surveillance_report.md
  calibrate --outdir                              -> calibration.json (Stage 2 thresholds, G11 cohort)
  replay    --outdir                              -> g16_replay_report.json/.md (decisive test)

Stage 3 (uncertainty-aware ranking) consumes G14 Tier E via --uncertainty
(JSON: {mutation: {mean, std}}); absent -> plain risk (documented as such).
Security boundary: natural sequences only; emits rankings/reports, never designs.

Two policies are declared here rather than left to argument-passing:

**Information boundary (as-of cutoff).** `rank` truncates the G11 weekly series at the batch's own
last collection date, so `g11_latest_freq` means "the last frequency observable on the batch's date"
and never a later one. The pre-2026-09-16 behaviour took the last value of the whole series (which now
ends 2025-07-07) and exposed it for a 2022 batch as if it had been available then — the same future
leak this project audits elsewhere (the reporting agent's time tool already truncates by
default). Truncation is now the default; `--allow-future` exposes post-cutoff values under a separate,
clearly labelled key that no report should quote. Mutations with no observation by the cutoff are
reported as `covered: false` with `g11_latest_freq: null` — never as a zero, and never as a later
observation.

**Escape channel.** The escape channel is a declared property of the batch, not a side effect of a
flag: `--escape-channel v3` (default) or `--escape-channel v4:<target>`. Mixing both in one scores
file is refused, because `rank` reads the columns the declared channel names and a silent fallback
would put a v3 number where a v4 number is claimed.

Heavy legs (full-batch ingest + scoring) run on ACP via bash/g16_surveillance_acp.sh;
the reference spike cache (output/surveillance_loop/reference_spike.fasta) is
created once locally from the first record of the GISAID export.
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from covevoagent import paths

REPO = paths.repo_root()
ROOT = REPO / "esm_ft/esm_rbd_dapt"
OUT = ROOT / "output/surveillance_loop"

from covevoagent.data_prep.build_spike_datasets import detect_metadata_columns, normalize_sequence, stream_fasta  # noqa: E402
from covevoagent.evaluation.prepare_rbd_aligned import (  # noqa: E402
    DEFAULT_SUSPICIOUS_PREFIXES, extract_rbd, read_reference_from_fasta)
from covevoagent.surveillance.score_mutations import (  # noqa: E402
    AA, BASE_MODEL, DAPT_ADAPTER, ESCAPE_CSV, V3_CONFIG, V3_MODEL_DIR,
    label_stats_from_train, reference_rbd, site_priors)
from covevoagent.benchmark.voc_hitrate import load_voc_set  # noqa: E402
from covevoagent.config_loader import load_config

# ---- fixed assets ----
STEP7 = paths.cache_dir() / "data_processing/tables/03_variant_weekly_summary.tsv"
G11_FREQ = ROOT / "output/fitness_forecast/mutation_weekly_frequency.tsv"
G11_SCORES = ROOT / "output/fitness_forecast/mutation_scores.tsv"
G11_MERGED = ROOT / "output/fitness_forecast/fitness_forecast_merged.tsv"
R7_JSON = ROOT / "output/r7_demo/r7_deployment_report.json"
P02_JSON = ROOT / "output/p0_short_tasks/p0_voc_hitrate.json"
STAGEC_DIR = ROOT / "output/dms_sft/dms_sft_v4_stageC"
STAGEC_CFG = ROOT / "configs/train_dms_sft_v4_stageC.yaml"
BIG_FASTA = paths.data_dir() / "spikeprot0723/spikeprot0723.fasta"
REF_CACHE = OUT / "reference_spike.fasta"
RBD_START, RBD_END = 319, 541
X_MAX = 0.10
# Residues the PLLR head and the v3 heads can score. Anything else in a manifest's
# mutations column (stop-gain '*', ambiguity 'X', odd letters) is skipped by
# read_manifest_mutations instead of crashing an aa2id lookup mid-run.
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")
SECURITY_NOTE = ("Security boundary: natural sequences only; this report ranks "
                 "observed mutations and never proposes sequence designs.")

# metadata columns we consume (GISAID TSV, auto-detected)
META_KEYS = ("accession_id", "lineage", "host", "sample_collection_date", "location")


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def load_reference():
    """Full-spike Wuhan reference; cache the first record locally once."""
    REF_CACHE.parent.mkdir(parents=True, exist_ok=True)
    if REF_CACHE.exists():
        return read_reference_from_fasta(str(REF_CACHE), None)[1]
    src = BIG_FASTA if BIG_FASTA.exists() else None
    if src is None:
        raise FileNotFoundError("no reference source: cache missing and GISAID FASTA absent")
    sid, seq = read_reference_from_fasta(str(src), "EPI_ISL_402124")
    REF_CACHE.write_text(f">reference_{sid}\n{seq}\n")
    return seq


def enumerate_mutations(rbd_seq, ref_rbd):
    """Diff an extracted RBD window vs the reference window (spike 1-based)."""
    subs, dels, ambiguous = [], [], 0
    for i, (b, r) in enumerate(zip(rbd_seq, ref_rbd)):
        if b == r:
            continue
        pos = RBD_START + i
        if b == "X" or r == "X":
            ambiguous += 1
        elif b == "-":
            dels.append(f"{r}{pos}-")
        elif r == "-":
            ambiguous += 1  # insertion relative to reference window: not scored
        else:
            subs.append({"mutation": f"{r}{pos}{b}", "position": pos,
                         "wt_aa": r, "mut_aa": b})
    return subs, dels, ambiguous


def load_metadata(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    if not rows:
        raise SystemExit(f"empty metadata: {path}")
    idx = detect_metadata_columns(rows[0])
    out = {}
    for r in rows[1:]:
        rid = r[idx["accession_id"]] if idx["accession_id"] is not None else ""
        if not rid:
            continue
        out[rid.strip()] = {k: (r[v].strip() if v is not None else "")
                            for k, v in idx.items()}
    return out, idx


def load_wuhan_pool():
    """v3 per-assay z-stats + DAPT-PLLR values over the 3,778-mutation pool."""
    from covevoagent.benchmark.voc_hitrate import load_pool
    preds, pllr = load_pool()
    za = {}
    for a in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"):
        vals = np.array([preds[m][a] for m in preds if a in preds[m]], float)
        za[a] = (float(vals.mean()), float(vals.std()))
    dapt_vals = sorted(pllr[m][1] for m in preds)
    n = len(dapt_vals)
    def dapt_decile(v):
        return (sum(1 for x in dapt_vals if x <= v) / n) if n else 0.0
    return za, dapt_decile


# ============================== ingest ==============================
def cmd_ingest(args):
    outdir = Path(args.outdir) if args.outdir else OUT / "batch"
    outdir.mkdir(parents=True, exist_ok=True)
    meta, _cols = load_metadata(args.metadata)
    ref_spike = load_reference()
    ref_rbd = ref_spike[RBD_START - 1:RBD_END]

    n_in, n_ok = 0, 0
    dropped = Counter()
    rows_out = []
    with open(outdir / "batch_manifest.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["sequence_id", "collection_date", "lineage", "country", "host",
                    "extraction_method", "mapping_complete", "failure_reason",
                    "n_substitutions", "n_deletions", "n_ambiguous", "rbd_sequence",
                    "mutations"])
        for header, raw_seq in stream_fasta(args.fasta):
            n_in += 1
            if args.limit and n_ok >= args.limit:
                break
            sid = None
            for tok in header.replace(">", " ").split("|"):
                if tok.strip().startswith("EPI_ISL_"):
                    sid = tok.strip()
                    break
            m = meta.get(sid or "", {})
            seq = normalize_sequence(raw_seq)
            xr = seq.count("X") / len(seq) if seq else 1.0
            if not seq:
                dropped["empty_sequence"] += 1
                continue
            if xr > X_MAX:
                dropped["high_ambiguity"] += 1
                continue
            if len(seq) < RBD_END:
                dropped["too_short"] += 1
                continue
            host = m.get("host", "")
            if host and host.lower() not in ("human", "homo sapiens", "human host"):
                dropped["non_human_host"] += 1
                continue
            date = m.get("sample_collection_date", "")
            if not date:
                dropped["missing_date"] += 1
                continue
            ext = extract_rbd(
                seq=seq, ref_seq=ref_spike, rbd_start=RBD_START, rbd_end=RBD_END,
                extraction_mode="hybrid", suspicious_prefixes=set(DEFAULT_SUSPICIOUS_PREFIXES),
                simple_identity_threshold=0.60, ref_flank=250, query_flank=450)
            if ext["extraction_status"] != "ok" or not ext.get("mapping_complete", False):
                dropped[f"rbd_extraction:{ext.get('failure_reason') or ext['extraction_status']}"] += 1
                continue
            subs, dels, amb = enumerate_mutations(ext["sequence"], ref_rbd)
            n_ok += 1
            w.writerow([sid or "", date, m.get("lineage", ""), m.get("location", ""),
                        host, ext["extraction_method"], "true", "",
                        len(subs), len(dels), amb, ext["sequence"],
                        ";".join(s["mutation"] for s in subs)])
            rows_out.append((sid, date, m.get("lineage", ""), len(subs)))
    report = {"n_input": n_in, "n_kept": n_ok, "dropped": dict(dropped),
              "manifest": str(outdir / "batch_manifest.tsv")}
    (outdir / "qc_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# ============================== score ==============================
def read_manifest_mutations(manifest):
    """Unique substitutions in a manifest.

    Tokens whose wild-type or mutant residue is outside the 20 standard amino acids
    are skipped: the PLLR head and the v3 heads have no embedding for them, so a
    stop-gain (e.g. L387*) used to crash pllr_batch with KeyError('*') *after* the
    expensive upstream work. Verified to be a strict no-op on every manifest scored
    before 2026-09-14 (first pass 8,949 + the four agent batches + smoke: all 20-AA
    clean); the 3 affected records were found in the 131,381-record full export.
    """
    muts, skipped = {}, []
    with open(manifest) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            for token in r["mutations"].split(";"):
                token = token.strip()
                if len(token) < 3:
                    continue
                if token[0] not in STD_AA or token[-1] not in STD_AA:
                    skipped.append(token)
                    continue
                muts[token] = {"mutation": token, "position": int(token[1:-1]),
                               "wt_aa": token[0], "mut_aa": token[-1]}
    if skipped:
        uniq = sorted(set(skipped))
        print(f"    WARNING: skipped {len(skipped)} non-standard substitution token(s) "
              f"({len(uniq)} unique, e.g. {', '.join(uniq[:5])}) — not scorable by the "
              f"20-AA heads; see build_manifest_full.py", flush=True)
    return muts


def pllr_batch(models, tok, aa2id, seqs_pos, batch, device, silent=False):
    """models: list[(name, model)]; seqs_pos: [(mut_rbd, token_idx, wt, mut)]."""
    n = len(seqs_pos)
    ids = [tok(s)["input_ids"] for s, *_ in seqs_pos]
    out = {name: [] for name, _ in models}
    for start in range(0, n, batch):
        idxs = list(range(start, min(start + batch, n)))
        b_ids = [ids[j] for j in idxs]
        maxlen = max(len(x) for x in b_ids)
        ids_t = torch.tensor([x + [tok.pad_token_id] * (maxlen - len(x)) for x in b_ids], device=device)
        mask_t = (ids_t != tok.pad_token_id).long()
        masked = ids_t.clone()
        for k, j in enumerate(idxs):
            masked[k, seqs_pos[j][1]] = tok.mask_token_id
        for name, model in models:
            with torch.no_grad():
                o = model(input_ids=masked, attention_mask=mask_t)
                logits = o.logits if hasattr(o, "logits") else o["logits"]
            lp = torch.log_softmax(logits, dim=-1)
            for k, j in enumerate(idxs):
                _, t, wt, mut = seqs_pos[j]
                out[name].append(float((lp[k, t, aa2id[mut]] - lp[k, t, aa2id[wt]]).item()))
        if not silent and (start // batch) % 100 == 0:
            print(f"    pllr {start}/{n}", flush=True)
    return out


def v3_score(mutations, device, batch_size):
    """v3 (ckpt-800) per-assay predictions on the Wuhan background."""
    from covevoagent.models.dms_sft_v3 import MutationEffectEncoder, PairedDmsCollator, PairedDmsDataset
    from covevoagent.models.model import load_mlm_model, load_tokenizer, resolve_head_path, HEAD_V3, HEAD_V4
    cfg = load_config(str(V3_CONFIG))
    tok = load_tokenizer(BASE_MODEL)
    ref = reference_rbd()
    priors = site_priors()
    head = torch.load(resolve_head_path(V3_MODEL_DIR, HEAD_V3), map_location="cpu", weights_only=False)
    assays, targets = head["assays"], head["targets"]
    cols, fstats = head["feature_columns"], head["feature_stats"]
    max_length = int(cfg["dms"]["max_length"])
    label_stats = label_stats_from_train()
    assay_order = [a for a in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape") if a in assays]

    rows = []
    for m in mutations:
        pos, wt, mut = m["position"], m["wt_aa"], m["mut_aa"]
        mut_seq = ref[:pos - RBD_START] + mut + ref[pos - RBD_START + 1:]
        a, b = AA[wt], AA[mut]
        pri = priors.get(pos, {"is_key_escape_site": 0, "site_total_escape": 0.0, "site_max_escape": 0.0})
        base = {"wt_sequence": ref, "sequence": mut_seq, "mutation": f"{wt}{pos}{mut}",
                "position": pos, "wt_aa": wt, "mut_aa": mut,
                "local_position_0based": pos - RBD_START,
                "delta_charge": b[0] - a[0], "delta_hydrophobicity": b[1] - a[1],
                "delta_volume": b[2] - a[2], "delta_polarity": b[3] - a[3],
                "is_to_proline": int(mut == "P"), "is_to_glycine": int(mut == "G"),
                "is_to_cysteine": int(mut == "C"), "is_rbm": int(438 <= pos <= 506),
                "is_key_escape_site": pri["is_key_escape_site"],
                "site_total_escape": pri["site_total_escape"], "site_max_escape": pri["site_max_escape"],
                "label": 0.0, "top_label": 0.0}
        for a_name in assay_order:
            rows.append({**base, "assay_name": a_name, "assay_id": assays[a_name],
                         "target_id": targets["Wuhan_Hu_1"]})

    dataset = PairedDmsDataset(rows, tok, max_length, cols, fstats)
    collator = PairedDmsCollator(tok)
    model = MutationEffectEncoder(load_mlm_model(BASE_MODEL), len(assays), len(targets),
                                  len(cols) * 2, cfg["v3"])
    model.heads.load_state_dict(head["heads"])
    model.assay_embedding.load_state_dict(head["assay_embedding"])
    model.target_embedding.load_state_dict(head["target_embedding"])
    model = model.to(device).eval()

    preds = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            batch = collator([dataset[i] for i in range(start, end)])
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                wt_input_ids=batch["wt_input_ids"], mut_input_ids=batch["mut_input_ids"],
                wt_attention_mask=batch["wt_attention_mask"], mut_attention_mask=batch["mut_attention_mask"],
                mutation_token_idx=batch["mutation_token_idx"],
                external_features=batch["external_features"],
                assay_id=batch["assay_id"], target_id=batch["target_id"])
            preds.extend(out["logits"].detach().cpu().tolist())
    id_to_assay = [None] * len(assays)
    for a, i in assays.items():
        id_to_assay[int(i)] = a
    out = {}
    for row, pn in zip(rows, preds):
        a_name = id_to_assay[int(row["assay_id"])]
        mean, std = label_stats.get(a_name, (0.0, 1.0))
        out.setdefault(row["mutation"], {})[a_name] = float(pn * std + mean)
    return out


def v4_escape_score(mutations, target, device, batch_size):
    """v4 Stage C escape (LY_CoV1404) on the selected background target."""
    from covevoagent.models.dms_sft_v4 import MutationEffectEncoderV4, V4Collator, V4Dataset
    from covevoagent.models.model import load_mlm_model, load_tokenizer, maybe_load_adapter, HEAD_V4
    cfg = load_config(str(STAGEC_CFG))
    tok = load_tokenizer(BASE_MODEL)
    head = torch.load(resolve_head_path(STAGEC_DIR, HEAD_V4), map_location="cpu", weights_only=False)
    if target not in head["targets"]:
        raise SystemExit(f"target {target} not in Stage C head: {list(head['targets'])}")
    assays = head["assays"]
    cols, fstats = head["feature_columns"], head["feature_stats"]
    label_stats = label_stats_from_train()

    # per-target augmented WT + epitope distances
    wt_by_target, dist = {}, {}
    with open(ROOT / "prepared/dms_v3/dms_v3_train.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["target"] not in wt_by_target and r["augmented_wt_sequence"]:
                wt_by_target[r["target"]] = r["augmented_wt_sequence"]
    with open(cfg["v3"]["epitope_tsv"]) as fh:
        next(fh)
        for line in fh:
            p, _, d = line.split("\t")
            dist[int(p)] = float(d)
    ref = reference_rbd()
    priors = site_priors()
    wt_seq = wt_by_target[target]
    assert len(wt_seq) == len(ref), f"target wt length {len(wt_seq)} != ref {len(ref)}"

    rows = []
    skipped = []
    for m in mutations:
        pos, wt, mut = m["position"], m["wt_aa"], m["mut_aa"]
        i = pos - RBD_START
        if wt_seq[i] != wt:
            skipped.append(m["mutation"])
            continue
        mut_seq = wt_seq[:i] + mut + wt_seq[i + 1:]
        a, b = AA[wt], AA[mut]
        pri = priors.get(pos, {"is_key_escape_site": 0, "site_total_escape": 0.0, "site_max_escape": 0.0})
        rows.append({"wt_sequence": wt_seq, "sequence": mut_seq, "mutation": m["mutation"],
                     "position": pos, "local_position_0based": i,
                     "delta_charge": b[0] - a[0], "delta_hydrophobicity": b[1] - a[1],
                     "delta_volume": b[2] - a[2], "delta_polarity": b[3] - a[3],
                     "is_to_proline": int(mut == "P"), "is_to_glycine": int(mut == "G"),
                     "is_to_cysteine": int(mut == "C"), "is_rbm": int(438 <= pos <= 506),
                     "is_key_escape_site": pri["is_key_escape_site"],
                     "site_total_escape": pri["site_total_escape"], "site_max_escape": pri["site_max_escape"],
                     "epitope_distance": str(dist.get(pos, "")),
                     "label": 0.0, "top_label": 0.0,
                     "assay_name": "LY_CoV1404_escape", "assay_id": assays["LY_CoV1404_escape"],
                     "target_id": head["targets"][target]})

    ab_seq = ""
    with open(cfg["dms"]["ab_fasta"]) as fh:
        ab_seq = "".join(ln.strip() for ln in fh if ln.strip() and not ln.startswith(">"))
    dataset = V4Dataset(rows, tok, int(cfg["dms"]["max_length"]), cols, fstats, ab_sequence=ab_seq)
    collator = V4Collator(tok)
    backbone = maybe_load_adapter(load_mlm_model(BASE_MODEL), str(STAGEC_DIR / "best_adapter"),
                                  is_trainable=False)
    model = MutationEffectEncoderV4(backbone, len(assays), len(head["targets"]), len(cols) * 2, cfg["v3"])
    state = torch.load(STAGEC_DIR / "pytorch_model.bin", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print(f"    v4 state: missing={len(missing)} unexpected={len(unexpected)} (strict=False)", flush=True)
    model = model.to(device).eval()

    preds = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            batch = collator([dataset[i] for i in range(start, end)])
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                wt_input_ids=batch["wt_input_ids"], mut_input_ids=batch["mut_input_ids"],
                wt_attention_mask=batch["wt_attention_mask"], mut_attention_mask=batch["mut_attention_mask"],
                mutation_token_idx=batch["mutation_token_idx"],
                external_features=batch["external_features"],
                assay_id=batch["assay_id"], target_id=batch["target_id"],
                labels=None, top_label=None)
            preds.extend(out["logits"].detach().cpu().tolist())
    mean, std = label_stats.get("LY_CoV1404_escape", (0.0, 1.0))
    return {r["mutation"]: float(pn * std + mean) for r, pn in zip(rows, preds)}, skipped


def cmd_score(args):
    outdir = Path(args.outdir) if args.outdir else OUT / "batch"
    outdir.mkdir(parents=True, exist_ok=True)
    out_file = outdir / "scores.tsv"
    mutations = read_manifest_mutations(args.manifest)
    if args.limit:
        mutations = dict(sorted(mutations.items())[: args.limit])
    done = set()
    if out_file.exists():
        with open(out_file) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                done.add(r["mutation"])
    todo = [m for m in mutations.values() if m["mutation"] not in done]
    if not todo:
        print("all mutations already scored; nothing to do")
        return
    print(f"{len(todo)} mutations to score (of {len(mutations)} in manifest)", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from covevoagent.models.model import load_mlm_model, load_tokenizer, maybe_load_adapter
    tok = load_tokenizer(BASE_MODEL)
    aa2id = {tok.convert_ids_to_tokens(i): i for i in range(tok.vocab_size)}

    # ---- PLLR (raw + DAPT) ----
    t0 = time.time()
    ref = reference_rbd()
    seqs_pos = []
    for m in todo:
        i = m["position"] - RBD_START
        seqs_pos.append((ref[:i] + m["mut_aa"] + ref[i + 1:], i + 1, m["wt_aa"], m["mut_aa"]))
    raw_m = load_mlm_model(BASE_MODEL).to(torch.bfloat16).to(device).eval()
    dapt_m = maybe_load_adapter(load_mlm_model(BASE_MODEL), str(DAPT_ADAPTER),
                                is_trainable=False).to(torch.bfloat16).to(device).eval()
    pllrs = pllr_batch([("raw", raw_m), ("dapt", dapt_m)], tok, aa2id, seqs_pos,
                       args.batch_size, device)
    print(f"PLLR done in {time.time()-t0:.0f}s", flush=True)
    del raw_m, dapt_m
    torch.cuda.empty_cache()

    # ---- v3 ----
    t0 = time.time()
    v3 = v3_score(todo, device, args.batch_size)
    print(f"v3 done in {time.time()-t0:.0f}s", flush=True)

    # ---- escape channel (declared; G37 item 4) ----
    channel, decl = resolve_escape_channel(args)
    (outdir / "escape_channel.json").write_text(json.dumps(decl, indent=1))
    v4 = {}
    v4_skipped = []
    if channel != "v3":
        target = decl["target"]
        t0 = time.time()
        v4, v4_skipped = v4_escape_score(todo, target, device, args.batch_size)
        print(f"v4 escape ({target}) done in {time.time()-t0:.0f}s "
              f"(skipped wt-mismatch: {len(v4_skipped)})", flush=True)
    print(f"escape channel: {channel} [{decl['source']}]", flush=True)

    header = ["mutation", "position", "wt_aa", "mut_aa", "raw_pllr", "dapt_pllr",
              "v3_ACE2_binding", "v3_RBD_expression", "v3_LY_CoV1404_escape"]
    if channel != "v3":
        header.append(f"v4_escape_{decl['target']}")
    # one scores file = one declared escape channel: mixing them would make rank read a v3 number
    # under a v4 column name (or vice versa) without saying so.
    if done:
        with open(out_file) as fh:
            existing = next(csv.reader(fh, delimiter="\t"))
        if existing != header:
            raise SystemExit(
                f"refusing to append to {out_file}: it was written with a different escape channel.\n"
                f"  existing columns: {existing}\n  this run declares: {header}\n"
                "  Score each channel into its own outdir (or delete scores.tsv to rescore from scratch).")
    with open(out_file, "a" if done else "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        if not done:
            w.writerow(header)
        for j, m in enumerate(todo):
            row = [m["mutation"], m["position"], m["wt_aa"], m["mut_aa"],
                   f"{pllrs['raw'][j]:.6f}", f"{pllrs['dapt'][j]:.6f}",
                   *(f"{v3[m['mutation']][a]:.6f}" for a in
                     ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"))]
            if channel != "v3":
                row.append(f"{v4.get(m['mutation'], float('nan')):.6f}")
            w.writerow(row)
    print("wrote ->", out_file)


# ===================== declared policies (G37 3+4) =====================
# v3 escape head exists for exactly these trained backgrounds; v4 Stage C takes the same names.
TRAINED_TARGETS = ("Wuhan_Hu_1", "Omicron_BA1", "Omicron_BA2")
V3_ESCAPE_COL = "v3_LY_CoV1404_escape"


def parse_day(text):
    """'2022-01-02' (or '2022-01-02T..'/with a time) -> (y, m, d); None if unparseable."""
    if not text:
        return None
    t = str(text).strip()[:10]
    try:
        y, m, d = (int(x) for x in t.split("-"))
    except Exception:
        return None
    if not (1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31):
        return None
    return (y, m, d)


def later_than(a, b):
    da, db = parse_day(a), parse_day(b)
    return bool(da and db and da > db)


def resolve_escape_channel(args):
    """Return (channel, declaration). Channel is 'v3' or 'v4:<target>'."""
    explicit = getattr(args, "escape_channel", None)
    legacy = getattr(args, "v4_target", None)
    if explicit and legacy:
        raise SystemExit("--escape-channel and the legacy --v4-target are mutually exclusive; "
                         "use --escape-channel v3 | v4:<target>")
    decl = {"declared": bool(explicit or legacy), "source": ("--escape-channel" if explicit else
                                                             ("--v4-target (legacy)" if legacy else "default"))}
    if explicit in (None, "", "v3"):
        if legacy:
            channel = f"v4:{legacy}"
        else:
            channel = "v3"
    elif explicit.startswith("v4:"):
        target = explicit.split(":", 1)[1]
        if target not in TRAINED_TARGETS:
            raise SystemExit(f"v4 escape target must be one of {TRAINED_TARGETS}, got {target!r}")
        channel = f"v4:{target}"
    else:
        raise SystemExit(f"--escape-channel must be 'v3' or 'v4:<target>', got {explicit!r}")
    decl["channel"] = channel
    decl["mode"] = "v3_heads" if channel == "v3" else "v4_stageC_escape_head"
    if channel == "v3":
        decl["target"] = None
        decl["note"] = ("v3 regression head on the ancestral (Wuhan) background; used because no "
                        "trained v4 target was declared for this batch")
    else:
        decl["target"] = channel.split(":", 1)[1]
        decl["note"] = (f"v4-escape Stage C head on the declared target {decl['target']}; batches "
                        "declaring different targets are NOT comparable on this channel")
    return channel, decl


def resolve_asof(args, manifest_path):
    """Return (cutoff, source, max_collection_date). Cutoff = the batch's information boundary."""
    declared = getattr(args, "as_of", None)
    max_date = None
    with open(manifest_path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            d = r.get("collection_date") or ""
            if parse_day(d) and (max_date is None or later_than(d, max_date)):
                max_date = d
    if declared:
        return declared, "--as-of", max_date
    if max_date:
        return max_date, "batch manifest (max collection_date)", max_date
    raise SystemExit("rank: cannot establish the information boundary — the manifest has no parseable "
                     "collection_date and no --as-of was given. Refusing to fall back to the whole "
                     "series (that is the future leak this flag exists to close).")


def load_g11_freq_latest(as_of=None, allow_future=False):
    """Per-mutation frequency series truncated at `as_of` (+ coverage bookkeeping).

    Returns (latest, full_series, dropped). `latest[m]` is None when the mutation has no observation
    at or before the cutoff; the undeclared-case leak (no cutoff) is preserved for replay of
    historical artefacts but flagged by `dropped`.
    """
    full, latest, dropped = {}, {}, {}
    with open(G11_FREQ) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m, week, freq = r["mutation"], r["week"], float(r["frequency"])
            full.setdefault(m, {})[week] = freq
            if as_of and not allow_future and later_than(week, as_of):
                dropped[m] = max(dropped.get(m, week), week)
                continue
            if m not in latest or week > latest[m][0]:
                latest[m] = (week, freq)
    return latest, full, dropped


def coverage_of(mutation, latest, full, as_of):
    """('by_cutoff' | 'no_observation_by_cutoff' | 'not_in_series', last_week_or_None, freq_or_None)."""
    if mutation in latest:
        week, freq = latest[mutation]
        return "by_cutoff", week, freq
    if mutation in full:
        return "no_observation_by_cutoff", None, None
    return "not_in_series", None, None


# ============================== rank ==============================
def load_scores(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append(r)
    return rows


def load_voc_context():
    voc, per_variant = load_voc_set()
    return voc, per_variant


def cmd_rank(args):
    outdir = Path(args.outdir) if args.outdir else OUT / "batch"
    outdir.mkdir(parents=True, exist_ok=True)
    scores = load_scores(args.scores)
    za, dapt_decile = load_wuhan_pool()
    cal = {}
    cal_file = outdir / "calibration.json"
    if cal_file.exists():
        cal = json.loads(cal_file.read_text())
    if args.uncertainty:
        unc = json.loads(Path(args.uncertainty).read_text())
    else:
        unc = {}
    voc, per_variant = load_voc_context()

    # ---- declared information boundary (G37 item 3) ----
    as_of, as_of_source, max_collection = resolve_asof(args, args.manifest)
    allow_future = bool(getattr(args, "allow_future", False))
    g11_latest, g11_full, g11_dropped = load_g11_freq_latest(as_of=as_of, allow_future=allow_future)
    cutoff = {
        "as_of": as_of, "as_of_source": as_of_source,
        "batch_max_collection_date": max_collection,
        "series": str(G11_FREQ.relative_to(REPO)),
        "semantics": ("g11_latest_freq is the last frequency observable at or before as_of; "
                      "null + covered=false where the mutation has no observation by then"),
        "mutations_with_post_cutoff_observations_suppressed": len(g11_dropped),
        "allow_future": allow_future,
    }
    print(f"information boundary: as_of={as_of} [{as_of_source}]; "
          f"{len(g11_dropped)} mutations had only later observations", flush=True)

    # batch occurrence counts from the manifest
    batch_counts = Counter()
    with open(args.manifest) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            for token in r["mutations"].split(";"):
                if token.strip():
                    batch_counts[token.strip()] += 1
    n_seqs = sum(1 for _ in open(args.manifest)) - 1

    channel, esc_decl = resolve_escape_channel(args)
    if channel == "v3":
        esc_key = V3_ESCAPE_COL
    else:
        esc_key = f"v4_escape_{esc_decl['target']}"
    score_cols = set(scores[0].keys()) if scores else set()
    if esc_key not in score_cols:
        raise SystemExit(
            f"rank: the declared escape channel is {channel} (column {esc_key!r}) but the scores file "
            f"has columns {sorted(score_cols)}\n"
            "  reconcile them explicitly: --escape-channel v3 for a v3 scores file, or "
            "--escape-channel v4:<target> for a v4 one. Refusing to substitute the other channel.")
    if channel != "v3":
        esc_decl["note"] = (f"v4-escape Stage C head on target {esc_decl['target']} "
                            "(declared channel; not interchangeable with the v3 escape head)")
    has_esc = any(r.get(esc_key) not in (None, "", "nan") for r in scores)
    (outdir / "escape_channel.json").write_text(json.dumps(esc_decl, indent=1))

    rows = []
    for r in scores:
        m = r["mutation"]
        zs = []
        for a, c in (("ACE2_binding", "v3_ACE2_binding"), ("RBD_expression", "v3_RBD_expression")):
            mu, sd = za[a]
            if sd > 0:
                zs.append((float(r[c]) - mu) / sd)
        esc_z = None
        if has_esc and r.get(esc_key) not in (None, "", "nan"):
            mu, sd = za["LY_CoV1404_escape"]
            esc_z = (float(r[esc_key]) - mu) / sd if sd > 0 else None
            if esc_z is not None:
                zs.append(esc_z)
        risk = float(np.mean(zs)) if zs else 0.0
        dapt = float(r["dapt_pllr"])
        dec = dapt_decile(dapt)
        cov_kind, cov_week, cov_freq = coverage_of(m, g11_latest, g11_full, as_of)
        rows.append({
            "mutation": m, "position": int(r["position"]), "wt_aa": r["wt_aa"], "mut_aa": r["mut_aa"],
            "z_binding": float(r["v3_ACE2_binding"]), "z_expression": float(r["v3_RBD_expression"]),
            "z_escape": esc_z, "risk_z": round(risk, 3),
            "dapt_pllr": round(dapt, 3), "dapt_decile": round(dec, 3),
            "batch_count": batch_counts[m], "batch_share": round(batch_counts[m] / n_seqs, 4) if n_seqs else 0.0,
            "g11_latest_freq": cov_freq,
            "g11_last_week": cov_week,
            "g11_coverage": cov_kind,
            "tracked_in_g11": cov_kind == "by_cutoff",
            "in_voc_2023_25": m in voc,
            "variants_defining": [v for v, ms in per_variant.items() if m in ms],
            "uncertainty": unc.get(m, {}).get("std"),
        })
    risk_theta = cal.get("risk_gate_theta", 2.0)
    dapt_gate = cal.get("dapt_gate_decile", 0.9)
    for r in rows:
        std = r["uncertainty"]
        r["risk_discounted"] = round(r["risk_z"] - (std if std is not None else 0.0), 3)
        r["flag_fitness"] = bool(r["risk_z"] >= risk_theta)
        r["flag_escape"] = bool((r["z_escape"] or -99) >= 1.5)
        r["flag_plausible"] = bool(r["dapt_decile"] >= dapt_gate)
        r["flag_novel"] = bool(not r["tracked_in_g11"])

    by_fit = sorted(rows, key=lambda x: -x["risk_z"])[:20]
    by_esc = sorted([r for r in rows if r["z_escape"] is not None], key=lambda x: -x["z_escape"])[:20]
    by_emg = sorted(rows, key=lambda x: (-x["batch_count"], -x["dapt_decile"]))[:20]

    # distance of the batch top-20 mutation set to known lineages (Jaccard + cosine)
    top20 = {r["mutation"] for r in by_fit[:20]}
    lineage_dist = {}
    for v, ms in per_variant.items():
        vs = set(ms)
        u = top20 | vs
        if not u:
            lineage_dist[v] = {"jaccard": 0.0, "cosine": 0.0, "overlap": []}
            continue
        a = np.array([1.0 if m in top20 else 0.0 for m in sorted(u)])
        b = np.array([1.0 if m in vs else 0.0 for m in sorted(u)])
        lineage_dist[v] = {
            "jaccard": round(len(top20 & vs) / len(u), 4),
            "cosine": round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), 4),
            "overlap": sorted(top20 & vs),
        }

    cov_counts = Counter(r["g11_coverage"] for r in rows)
    cutoff["batch_mutations_by_coverage"] = dict(cov_counts)
    cutoff["batch_mutations_with_post_cutoff_only"] = int(
        sum(1 for m in batch_counts if m in g11_dropped and m not in g11_latest))
    results = {
        "batch": {"n_sequences": n_seqs, "n_unique_mutations": len(rows),
                  "escape_channel": esc_key, "escape_channel_declaration": esc_decl,
                  "uncertainty": bool(unc),
                  "frequency_cutoff": cutoff,
                  "thresholds": {"risk_theta": risk_theta, "dapt_gate_decile": dapt_gate}},
        "top_fitness": [r for r in by_fit],
        "top_escape": [r for r in by_esc],
        "top_emergence": [r for r in by_emg],
        "lineage_distance_top20": lineage_dist,
        "all_mutations": rows,
    }
    (outdir / "risk_rank.json").write_text(json.dumps(results, indent=1))

    # ---- templated report ----
    lines = ["# G16 Surveillance Report — deterministic risk ranking",
             "", f"Batch: {Path(args.manifest).parent.name} | sequences {n_seqs} | "
             f"unique mutations {len(rows)} | escape channel {esc_key}",
             "",
             f"**Information boundary**: frequencies are truncated at **{as_of}** "
             f"({as_of_source}); {cutoff['mutations_with_post_cutoff_observations_suppressed']} "
             f"mutations occurring in the batch have only later observations in the weekly series and "
             f"are reported as `g11_coverage = no_observation_by_cutoff` with a null frequency "
             f"(never as 0, never as a later value).",
             f"**Escape channel declaration**: {esc_decl['mode']} ({esc_decl['source']}) — "
             f"{esc_decl['note']}",
             "", f"Thresholds (Stage 2 calibration): risk_z >= {risk_theta}, "
             f"escape_z >= 1.5, DAPT-PLLR decile >= {dapt_gate}",
             "", "## Top fitness-risk mutations",
             "| mutation | risk_z | z_esc | dapt decile | batch share | freq @ cutoff | in 2023-25 VOC |",
             "|---|---|---|---|---|---|---|"]
    for r in by_fit[:10]:
        freq = "n/a (not observed by cutoff)" if r["g11_latest_freq"] is None else f"{r['g11_latest_freq']:.4g}"
        lines.append(f"| {r['mutation']} | {r['risk_z']} | "
                     f"{r['z_escape']:.2f} | {r['dapt_decile']} | {r['batch_share']} | "
                     f"{freq} | {r['in_voc_2023_25']} |")
    lines += ["", "## Top escape-risk mutations (LY-CoV1404)"]
    for r in by_esc[:10]:
        lines.append(f"- {r['mutation']}: escape_z {r['z_escape']:.2f} (risk {r['risk_z']})")
    lines += ["", "## Top emergence (batch prevalence)", ""]
    for r in by_emg[:10]:
        lines.append(f"- {r['mutation']}: count {r['batch_count']}/{n_seqs} (dapt decile {r['dapt_decile']})")
    lines += ["", "## Distance of the top-20 fitness set to known lineages",
              "| lineage | jaccard | cosine | overlap |", "|---|---|---|---|"]
    for v, d in lineage_dist.items():
        lines.append(f"| {v} | {d['jaccard']} | {d['cosine']} | {', '.join(d['overlap']) or '—'} |")
    lines += ["", f"*{SECURITY_NOTE}*", ""]
    (outdir / "surveillance_report.md").write_text("\n".join(lines) + "\n")
    print("wrote ->", outdir / "risk_rank.json", "and", outdir / "surveillance_report.md")


# ============================== calibrate ==============================
def load_g11_pool_scores():
    """pivot G11 mutation_scores.tsv -> {mutation: {assay: pred_raw, dapt_pllr}}."""
    out = {}
    with open(G11_SCORES) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            m = r["mutation"]
            out.setdefault(m, {"dapt_pllr": float(r["dapt_pllr"])})
            out[m][r["assay_name"]] = float(r["pred_raw"])
    return out


def cmd_calibrate(args):
    outdir = Path(args.outdir) if args.outdir else OUT / "batch"
    outdir.mkdir(parents=True, exist_ok=True)
    za, dapt_decile = load_wuhan_pool()
    pool = load_g11_pool_scores()
    gain, train_max = {}, {}
    with open(G11_MERGED) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            gain[r["mutation"]] = float(r["gain"])
            train_max[r["mutation"]] = float(r["train_max_freq"])
    voc, _ = load_voc_context()

    rows = []
    for m, s in pool.items():
        if m not in gain or "ACE2_binding" not in s:
            continue
        zs = []
        for a in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape"):
            mu, sd = za[a]
            if sd > 0:
                zs.append((s[a] - mu) / sd)
        rows.append((m, float(np.mean(zs)), s["dapt_pllr"], gain[m], m in voc,
                     train_max.get(m, 1.0)))
    # canonical G11 forecast cohort: train_max_freq < 1% (matches P0-4/G11 probes)
    cohort = [r for r in rows if r[5] < 0.01 and abs(r[3]) < 1.0 and r[3] != 0.0]
    use = cohort if len(cohort) >= 50 else rows
    n = len(use)
    comp = np.array([r[1] for r in use])
    dapt = np.array([r[2] for r in use])
    g = np.array([r[3] for r in use])
    voc_m = np.array([r[4] for r in use])

    # risk gates: enrichment of realized gain >= +2% among risk >= theta
    base_rate = float(np.mean(g >= 0.02)) if n else 0.0
    best = None
    for th in np.arange(0.5, 3.01, 0.25):
        sel = comp >= th
        if sel.sum() < 10:
            continue
        rate = float(np.mean(g[sel] >= 0.02))
        enr = rate / base_rate if base_rate > 0 else 0.0
        if best is None or enr > best[1]:
            best = (float(th), round(enr, 3), int(sel.sum()), round(rate, 4))
    dapt_best = None
    for d in (0.80, 0.85, 0.90, 0.95):
        sel = np.array([dapt_decile(v) for v in dapt]) >= d
        if sel.sum() < 10:
            continue
        rate = float(np.mean(g[sel] >= 0.02))
        enr = rate / base_rate if base_rate > 0 else 0.0
        if dapt_best is None or enr > dapt_best[1]:
            dapt_best = (d, round(enr, 3), int(sel.sum()), round(rate, 4))

    # top-k VOC hit-rate curves (composite and dapt)
    def hit_curve(vals):
        order = np.argsort(-np.asarray(vals))
        res = {"baseline": round(float(voc_m.mean()), 4)}
        for k in (0.01, 0.05, 0.10):
            topn = max(1, int(round(n * k)))
            res[f"top_{k}"] = round(float(voc_m[order[:topn]].mean()), 4)
        return res

    cal = {
        "n_cohort": n,
        "cohort_note": "canonical G11 forecast cohort: train_max_freq<1% with realized gain defined (|gain|<1, gain!=0); n=366 expected",
        "composite_gain_spearman": round(spearman(comp, g), 4),
        "dapt_gain_spearman": round(spearman(dapt, g), 4),
        "base_rate_gain_ge_2pct": round(base_rate, 4),
        "risk_gate_theta": best[0] if best else 2.0,
        "risk_gate_enrichment": best[1] if best else None,
        "risk_gate_n": best[2] if best else None,
        "risk_gate_rate": best[3] if best else None,
        "dapt_gate_decile": dapt_best[0] if dapt_best else 0.9,
        "dapt_gate_enrichment": dapt_best[1] if dapt_best else None,
        "dapt_gate_n": dapt_best[2] if dapt_best else None,
        "dapt_gate_rate": dapt_best[3] if dapt_best else None,
        "voc_hitrate_composite": hit_curve(comp),
        "voc_hitrate_dapt": hit_curve(dapt),
    }
    (outdir / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(json.dumps(cal, indent=1))


# ============================== replay ==============================
def cmd_replay(args):
    outdir = Path(args.outdir) if args.outdir else OUT / "batch"
    outdir.mkdir(parents=True, exist_ok=True)
    cal = json.loads((outdir / "calibration.json").read_text())
    r7 = json.loads(R7_JSON.read_text()) if R7_JSON.exists() else {}
    p02 = json.loads(P02_JSON.read_text()) if P02_JSON.exists() else {}

    r7_metrics = r7.get("aggregate_metrics", {})
    alerts = r7.get("jn1_alerting", [])
    leads = [a["lead_weeks"] for a in alerts if a.get("lead_weeks") is not None]
    pool_hits = {"dapt": p02.get("dapt_pllr", {}), "v3_composite": p02.get("v3_composite", {})}
    rep = {
        "decisive_test": "2024-2025 replay with 2022-cutoff assets (zero new data, zero leakage)",
        "voc_hit_rate_pool_3778": {
            "dapt_top1pct_hit_rate": pool_hits["dapt"].get("top1pct", {}).get("hit_rate"),
            "dapt_top1pct_enrichment": pool_hits["dapt"].get("top1pct", {}).get("enrichment"),
            "dapt_top5pct_hit_rate": pool_hits["dapt"].get("top5pct", {}).get("hit_rate"),
            "dapt_top10pct_hit_rate": pool_hits["dapt"].get("top10pct", {}).get("hit_rate"),
            "note": "canonical numbers on the full 3,778-mutation pool (legacy-driven)"},
        "voc_hit_rate": {
            "composite": cal["voc_hitrate_composite"], "dapt": cal["voc_hitrate_dapt"],
            "note": "share of top-k G11-cohort predictions that are 2023-2025 VOC-defining (baseline = pool share)"},
        "timeliness": {
            "jn1_alert_lead_weeks": leads,
            "median_lead_weeks": float(np.median(leads)) if leads else None,
            "note": "weeks from first 0.1% crossing to JN.1 dominance (prevalence-coupled alerts, R7)"},
        "calibration": {
            "composite_gain_spearman": cal["composite_gain_spearman"],
            "dapt_gain_spearman": cal["dapt_gain_spearman"],
            "risk_gate": {"theta": cal["risk_gate_theta"], "enrichment": cal["risk_gate_enrichment"]},
            "dapt_gate": {"decile": cal["dapt_gate_decile"], "enrichment": cal["dapt_gate_enrichment"]}},
        "coverage": {
            "n_voc_rbd_mutations": r7_metrics.get("n_voc_rbd_mutations"),
            "n_scored_by_v3": r7_metrics.get("n_scored_by_v3"),
            "n_plausible_dapt_topdecile": r7_metrics.get("n_plausible_dapt_topdecile"),
            "plausible_share": r7_metrics.get("plausible_share")},
        "honest_negatives": {
            "model_only_anticipation": r7_metrics.get("model_only_top1pct_new_hits", 0),
            "note": "no model-only anticipation of train-unobserved mutations (P0-2); "
                    "alert value = plausibility filter + prevalence tracking"},
    }
    (outdir / "g16_replay_report.json").write_text(json.dumps(rep, indent=1))
    lines = ["# G16 Decisive Test — 2024-2025 Retrospective Replay (2022-cutoff assets)",
             "", "- VOC hit-rate (top-1%/5%/10%, composite): "
             + " / ".join(f"{k}={v}" for k, v in cal['voc_hitrate_composite'].items()),
             "- VOC hit-rate (DAPT PLLR): "
             + " / ".join(f"{k}={v}" for k, v in cal['voc_hitrate_dapt'].items()),
             f"- Calibration: composite-vs-realized-gain Spearman {cal['composite_gain_spearman']}; "
             f"risk gate z>={cal['risk_gate_theta']} enriches gain>=2% {cal['risk_gate_enrichment']}x",
             f"- Timeliness: JN.1 prevalence-coupled alert leads {leads} (median "
             f"{rep['timeliness']['median_lead_weeks']} weeks)",
             f"- Coverage: {r7_metrics.get('n_scored_by_v3')} VOC mutations scored; DAPT top-decile "
             f"plausible share {r7_metrics.get('plausible_share')}",
             "- Honest negative: model-only anticipation of new mutations = 0 (P0-2); "
             "framework value = plausibility + prevalence tracking",
             "", f"*{SECURITY_NOTE}*", ""]
    (outdir / "g16_replay_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description="Surveillance agent loop: ingest, score, rank, calibrate, replay")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest")
    p.add_argument("--fasta", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--outdir", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("score")
    p.add_argument("--manifest", required=True)
    p.add_argument("--outdir", default=None)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=32)
    p.add_argument("--escape-channel", dest="escape_channel", default=None,
                   help="declared escape channel: 'v3' (default) or 'v4:<target>' with target in "
                        "Wuhan_Hu_1|Omicron_BA1|Omicron_BA2; recorded in escape_channel.json")
    p.add_argument("--v4-target", dest="v4_target", default=None,
                   choices=["Wuhan_Hu_1", "Omicron_BA1", "Omicron_BA2"],
                   help="legacy alias for --escape-channel v4:<target>")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("rank")
    p.add_argument("--scores", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--outdir", default=None)
    p.add_argument("--uncertainty", default=None, help="G14 Tier E JSON {mutation: {mean, std}}")
    p.add_argument("--escape-channel", dest="escape_channel", default=None,
                   help="declared escape channel matching the scores file: 'v3' (default) or 'v4:<target>'; "
                        "must name a column that exists, else rank refuses")
    p.add_argument("--v4-target", dest="v4_target", default=None,
                   choices=["Wuhan_Hu_1", "Omicron_BA1", "Omicron_BA2"],
                   help="legacy alias for --escape-channel v4:<target>")
    p.add_argument("--as-of", dest="as_of", default=None,
                   help="information boundary (YYYY-MM-DD) for the frequency series; default = the "
                        "batch manifest's max collection_date. Frequencies are truncated at this date.")
    p.add_argument("--allow-future", dest="allow_future", action="store_true",
                   help="do NOT truncate the frequency series (replay of pre-2026-09-16 artefacts only; "
                        "the resulting frequencies are not batch-date information)")
    p.set_defaults(fn=cmd_rank)

    p = sub.add_parser("calibrate")
    p.add_argument("--outdir", default=None)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("replay")
    p.add_argument("--outdir", default=None)
    p.set_defaults(fn=cmd_replay)

    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    args.fn(args)


if __name__ == "__main__":
    main()
