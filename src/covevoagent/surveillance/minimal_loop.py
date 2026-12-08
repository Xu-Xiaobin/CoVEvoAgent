#!/usr/bin/env python
"""Minimal batch loop: user-supplied manifest -> score -> rank.

This is deliberately *not* the historical GISAID ingest loop.  It takes a
manifest whose ``mutations`` column is already in Spike 1-based coordinates and
a user-supplied reference RBD, scores the substitutions with the primary
(no-prior) CoVEvo bundle, and writes the four artifacts consumed by
``covevoagent.reporting``:

    scores.tsv
    risk_rank.json
    qc_report.json
    surveillance_report.md

No GISAID sequence data, batch slicing, calibration, replay or web application
is included.  See ``docs/USAGE.md`` for the input formats and scope.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from covevoagent import paths
from covevoagent.config_loader import load_config
from covevoagent.models.covevo import CoVEvoEncoder, PairedDmsCollator, PairedDmsDataset
from covevoagent.models.model import (
    HEAD_COVEVO,
    load_mlm_model,
    load_tokenizer,
    maybe_load_adapter,
    resolve_head_path,
)
from covevoagent.surveillance.score_mutations import (
    AA,
    BASE_MODEL,
    DAPT_ADAPTER,
    COVEVO_MODEL_DIR,
    label_stats_from_train,
)

RBD_START = 319
RBD_END = 541
RBD_LENGTH = RBD_END - RBD_START + 1
DEFAULT_CONFIG = paths.repo_root() / "src/covevoagent/training/configs/covevo_primary.yaml"
SECURITY_NOTE = (
    "Security boundary: natural sequences are scored and ranked only; no design "
    "or enhanced-sequence recommendation is produced."
)


def read_reference_rbd(path: str | Path) -> str:
    """Read a full Spike or RBD sequence and return the Wuhan RBD window."""
    lines = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(">"):
                continue
            lines.append(line)
    seq = "".join(lines).upper()
    if not seq:
        raise SystemExit(f"empty reference: {path}")
    if len(seq) == RBD_LENGTH:
        return seq
    if len(seq) >= RBD_END:
        return seq[RBD_START - 1:RBD_END]
    raise SystemExit(
        f"reference length {len(seq)} is neither an RBD ({RBD_LENGTH} aa) nor a full Spike "
        f"long enough for residues {RBD_START}-{RBD_END}"
    )


def read_manifest(path: str | Path) -> tuple[dict[str, dict], int]:
    """Unique standard-amino-acid substitutions and the number of rows."""
    mutations: dict[str, dict] = {}
    skipped = []
    n_rows = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "mutations" not in reader.fieldnames:
            raise SystemExit(f"{path}: manifest needs a 'mutations' column")
        for row in reader:
            n_rows += 1
            for token in (row.get("mutations") or "").split(";"):
                token = token.strip()
                if len(token) < 3:
                    continue
                if token[0] not in "ACDEFGHIKLMNPQRSTVWY" or token[-1] not in "ACDEFGHIKLMNPQRSTVWY":
                    skipped.append(token)
                    continue
                mutations[token] = {
                    "mutation": token,
                    "position": int(token[1:-1]),
                    "wt_aa": token[0],
                    "mut_aa": token[-1],
                }
    if skipped:
        print(
            f"    WARNING: skipped {len(skipped)} non-standard token(s) "
            f"({', '.join(sorted(set(skipped))[:5])})",
            flush=True,
        )
    return mutations, n_rows


def pllr_batch(models, tokenizer, aa2id, seqs_pos, batch_size, device):
    """Masked-LM PLLR for [(mut_rbd, mutation_token_index, wt, mut), ...]."""
    n = len(seqs_pos)
    ids = [tokenizer(seq)["input_ids"] for seq, *_ in seqs_pos]
    out = {name: [] for name, _ in models}
    for start in range(0, n, batch_size):
        idxs = list(range(start, min(start + batch_size, n)))
        batch_ids = [ids[j] for j in idxs]
        maxlen = max(len(x) for x in batch_ids)
        ids_t = torch.tensor(
            [x + [tokenizer.pad_token_id] * (maxlen - len(x)) for x in batch_ids],
            device=device,
        )
        mask_t = (ids_t != tokenizer.pad_token_id).long()
        masked = ids_t.clone()
        for k, j in enumerate(idxs):
            masked[k, seqs_pos[j][1]] = tokenizer.mask_token_id
        for name, model in models:
            with torch.no_grad():
                logits = model(input_ids=masked, attention_mask=mask_t).logits
            logp = torch.log_softmax(logits, dim=-1)
            for k, j in enumerate(idxs):
                _, t, wt, mut = seqs_pos[j]
                out[name].append(float((logp[k, t, aa2id[mut]] - logp[k, t, aa2id[wt]]).item()))
        print(f"    pllr {start}/{n}", flush=True)
    return out


def load_primary_bundle(config_path: str | Path):
    cfg = load_config(str(config_path))
    tokenizer = load_tokenizer(BASE_MODEL)
    head = torch.load(resolve_head_path(COVEVO_MODEL_DIR, HEAD_COVEVO), map_location="cpu", weights_only=False)
    assays, targets = head["assays"], head["targets"]
    if "Wuhan_Hu_1" not in targets:
        raise SystemExit(f"primary head has no Wuhan_Hu_1 target: {list(targets)}")
    label_stats = label_stats_from_train()
    cols = list(head["feature_columns"])
    model = CoVEvoEncoder(
        load_mlm_model(BASE_MODEL),
        len(assays),
        len(targets),
        len(cols) * 2,
        cfg["covevo"],
    )
    model.heads.load_state_dict(head["heads"])
    model.assay_embedding.load_state_dict(head["assay_embedding"])
    model.target_embedding.load_state_dict(head["target_embedding"])
    model.eval()
    return cfg, tokenizer, head, model, label_stats


def predict_primary(mutations, ref, cfg, tokenizer, head, model, label_stats, batch_size, device):
    """Predict the three primary assays on the Wuhan-Hu-1 background."""
    assays = head["assays"]
    target_id = head["targets"]["Wuhan_Hu_1"]
    cols = list(head["feature_columns"])
    fstats = head["feature_stats"]
    max_length = int(cfg["dms"]["max_length"])
    assay_order = [a for a in ("ACE2_binding", "RBD_expression", "LY_CoV1404_escape") if a in assays]
    if not assay_order:
        raise SystemExit(f"no expected assays in primary head: {list(assays)}")

    rows = []
    for m in mutations:
        pos, wt, mut = m["position"], m["wt_aa"], m["mut_aa"]
        i = pos - RBD_START
        if i < 0 or i >= len(ref):
            continue
        if ref[i] != wt:
            print(f"    WARNING: {m['mutation']} wt {wt} != reference {ref[i]} at {pos}", flush=True)
            continue
        mut_seq = ref[:i] + mut + ref[i + 1:]
        a, b = AA[wt], AA[mut]
        base = {
            "wt_sequence": ref,
            "sequence": mut_seq,
            "mutation": m["mutation"],
            "position": pos,
            "wt_aa": wt,
            "mut_aa": mut,
            "local_position_0based": i,
            "delta_charge": b[0] - a[0],
            "delta_hydrophobicity": b[1] - a[1],
            "delta_volume": b[2] - a[2],
            "delta_polarity": b[3] - a[3],
            "is_to_proline": int(mut == "P"),
            "is_to_glycine": int(mut == "G"),
            "is_to_cysteine": int(mut == "C"),
            "is_rbm": int(438 <= pos <= 506),
            "is_key_escape_site": 0,
            "site_total_escape": 0.0,
            "site_max_escape": 0.0,
            "label": 0.0,
            "top_label": 0.0,
        }
        for assay in assay_order:
            rows.append({**base, "assay_name": assay, "assay_id": assays[assay], "target_id": target_id})

    if not rows:
        raise SystemExit("no scorable mutations after reference/length checks")
    dataset = PairedDmsDataset(rows, tokenizer, max_length, cols, fstats)
    collator = PairedDmsCollator(tokenizer)
    preds = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            batch = collator([dataset[i] for i in range(start, min(start + batch_size, len(dataset)))])
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                wt_input_ids=batch["wt_input_ids"],
                mut_input_ids=batch["mut_input_ids"],
                wt_attention_mask=batch["wt_attention_mask"],
                mut_attention_mask=batch["mut_attention_mask"],
                mutation_token_idx=batch["mutation_token_idx"],
                external_features=batch["external_features"],
                assay_id=batch["assay_id"],
                target_id=batch["target_id"],
            )
            preds.extend(out["logits"].detach().cpu().tolist())

    id_to_assay = [None] * len(assays)
    for name, idx in assays.items():
        id_to_assay[int(idx)] = name
    result: dict[str, dict[str, float]] = {}
    for row, value in zip(rows, preds):
        assay = id_to_assay[int(row["assay_id"])]
        mean, std = label_stats.get(assay, (0.0, 1.0))
        result.setdefault(row["mutation"], {})[assay] = float(value) * std + mean
    return result


def cmd_score(args):
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mutations, n_rows = read_manifest(args.manifest)
    ref = read_reference_rbd(args.reference)
    if args.limit:
        mutations = dict(sorted(mutations.items())[: args.limit])
    if not mutations:
        raise SystemExit("no scorable mutations in manifest")
    print(f"{len(mutations)} mutations to score (manifest rows={n_rows})", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg, tokenizer, head, model, label_stats = load_primary_bundle(args.config)
    model = model.to(device)
    aa2id = {tokenizer.convert_ids_to_tokens(i): i for i in range(tokenizer.vocab_size)}

    t0 = time.time()
    raw_model = load_mlm_model(BASE_MODEL).to(torch.bfloat16).to(device).eval()
    dapt_model = maybe_load_adapter(
        load_mlm_model(BASE_MODEL), str(DAPT_ADAPTER), is_trainable=False
    ).to(torch.bfloat16).to(device).eval()
    seqs_pos = []
    for m in mutations.values():
        i = m["position"] - RBD_START
        seqs_pos.append((ref[:i] + m["mut_aa"] + ref[i + 1:], i + 1, m["wt_aa"], m["mut_aa"]))
    pllrs = pllr_batch(
        [("raw", raw_model), ("dapt", dapt_model)],
        tokenizer,
        aa2id,
        seqs_pos,
        args.batch_size,
        device,
    )
    del raw_model, dapt_model
    torch.cuda.empty_cache()
    print(f"PLLR done in {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    v3 = predict_primary(
        list(mutations.values()), ref, cfg, tokenizer, head, model, label_stats, args.batch_size, device
    )
    print(f"primary score done in {time.time() - t0:.0f}s", flush=True)

    header = [
        "mutation",
        "position",
        "wt_aa",
        "mut_aa",
        "raw_pllr",
        "dapt_pllr",
        "v3_ACE2_binding",
        "v3_RBD_expression",
        "v3_LY_CoV1404_escape",
    ]
    with open(outdir / "scores.tsv", "w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(header)
        for idx, (name, m) in enumerate(mutations.items()):
            pred = v3.get(name, {})
            writer.writerow([
                name,
                m["position"],
                m["wt_aa"],
                m["mut_aa"],
                f"{pllrs['raw'][idx]:.6f}",
                f"{pllrs['dapt'][idx]:.6f}",
                f"{pred.get('ACE2_binding', float('nan')):.6f}",
                f"{pred.get('RBD_expression', float('nan')):.6f}",
                f"{pred.get('LY_CoV1404_escape', float('nan')):.6f}",
            ])
    (outdir / "qc_report.json").write_text(json.dumps({
        "n_input": n_rows,
        "n_kept": n_rows,
        "dropped": {},
        "note": "No ingest/QC was performed; this is the supplied manifest.",
    }, indent=1) + "\n")
    (outdir / "escape_channel.json").write_text(json.dumps({
        "mode": "covevo",
        "source": "v3 primary head",
        "column": "v3_LY_CoV1404_escape",
        "note": "Primary no-prior escape head (LY-CoV1404, Wuhan-Hu-1 background).",
    }, indent=1) + "\n")
    print(f"wrote -> {outdir / 'scores.tsv'}", flush=True)


def _zscores(values: list[float]) -> tuple[float, float]:
    vals = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if vals.size == 0:
        return 0.0, 1.0
    return float(vals.mean()), max(float(vals.std()), 1e-8)


def rank_scores(scores: list[dict], manifest: str | Path) -> dict:
    """Rank a scores table without GISAID/frequency/calibration inputs."""
    batch_counts = Counter()
    n_rows = 0
    with open(manifest, encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            n_rows += 1
            for token in (row.get("mutations") or "").split(";"):
                if token.strip():
                    batch_counts[token.strip()] += 1
    n_seqs = n_rows

    assays = {
        "binding": ("v3_ACE2_binding", "z_binding"),
        "expression": ("v3_RBD_expression", "z_expression"),
        "escape": ("v3_LY_CoV1404_escape", "z_escape"),
    }
    stats = {}
    for key, (col, _) in assays.items():
        stats[key] = _zscores([float(r[col]) for r in scores if r.get(col) not in (None, "", "nan")])
    dapt_sorted = sorted(float(r["dapt_pllr"]) for r in scores if r.get("dapt_pllr") not in (None, "", "nan"))

    rows = []
    for r in scores:
        mutation = r["mutation"]
        z = {}
        for key, (col, out_col) in assays.items():
            mean, std = stats[key]
            value = float(r[col]) if r.get(col) not in (None, "", "nan") else float("nan")
            z[out_col] = (value - mean) / std if math.isfinite(value) else None
        usable = [v for v in z.values() if v is not None]
        risk_z = float(np.mean(usable)) if usable else 0.0
        dapt = float(r["dapt_pllr"])
        decile = (sum(1 for x in dapt_sorted if x <= dapt) / len(dapt_sorted)) if dapt_sorted else 0.0
        rows.append({
            "mutation": mutation,
            "position": int(r["position"]),
            "wt_aa": r["wt_aa"],
            "mut_aa": r["mut_aa"],
            "z_binding": z["z_binding"],
            "z_expression": z["z_expression"],
            "z_escape": z["z_escape"],
            "risk_z": round(risk_z, 3),
            "risk_discounted": round(risk_z, 3),
            "dapt_pllr": round(dapt, 3),
            "dapt_decile": round(decile, 3),
            "batch_count": batch_counts[mutation],
            "batch_share": round(batch_counts[mutation] / n_seqs, 4) if n_seqs else 0.0,
            "g11_latest_freq": None,
            "g11_last_week": None,
            "g11_coverage": "not_available",
            "tracked_in_g11": False,
            "in_voc_2023_25": False,
            "variants_defining": [],
            "uncertainty": None,
            "flag_fitness": bool(risk_z >= 1.0),
            "flag_escape": bool((z["z_escape"] or -99) >= 1.5),
            "flag_plausible": bool(decile >= 0.9),
            "flag_novel": True,
        })

    by_fit = sorted(rows, key=lambda row: -row["risk_z"])[:20]
    by_esc = sorted([row for row in rows if row["z_escape"] is not None], key=lambda row: -row["z_escape"])[:20]
    by_emg = sorted(rows, key=lambda row: (-row["batch_count"], -row["dapt_decile"]))[:20]
    return {
        "batch": {
            "n_sequences": n_seqs,
            "n_unique_mutations": len(rows),
            "escape_channel": "v3_LY_CoV1404_escape",
            "escape_channel_declaration": {
                "mode": "covevo",
                "source": "v3 primary head",
                "note": "primary no-prior head; no Stage C channel",
            },
            "frequency_cutoff": None,
            "thresholds": {"risk_theta": 1.0, "dapt_gate_decile": 0.9},
            "minimal_loop": True,
            "ranking_semantics": "batch-relative z scores; no GISAID frequency or VOC context",
        },
        "top_fitness": by_fit,
        "top_escape": by_esc,
        "top_emergence": by_emg,
        "lineage_distance_top20": {},
        "all_mutations": rows,
    }


def cmd_rank(args):
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(args.scores, encoding="utf-8", errors="replace") as fh:
        scores = list(csv.DictReader(fh, delimiter="\t"))
    if not scores:
        raise SystemExit(f"empty scores file: {args.scores}")
    result = rank_scores(scores, args.manifest)
    (outdir / "risk_rank.json").write_text(json.dumps(result, indent=1) + "\n")

    lines = [
        "# Minimal CoVEvo batch report",
        "",
        f"Batch: {Path(args.manifest).parent.name} | sequences {result['batch']['n_sequences']} | "
        f"unique mutations {result['batch']['n_unique_mutations']}",
        "",
        "**Scope.** This is the minimal manifest -> score -> rank loop. It has no GISAID ingest, "
        "no frequency series, no VOC context and no calibrated risk thresholds; ranks are "
        "batch-relative and intended for functional triage only.",
        "",
        "## Top fitness-risk mutations",
        "| mutation | risk_z | z_escape | dapt decile | batch count |",
        "|---|---|---|---|---|",
    ]
    for row in result["top_fitness"][:10]:
        zesc = "n/a" if row["z_escape"] is None else f"{row['z_escape']:.2f}"
        lines.append(
            f"| {row['mutation']} | {row['risk_z']} | {zesc} | {row['dapt_decile']} | {row['batch_count']} |"
        )
    lines += ["", "## Top escape-ranked mutations", ""]
    for row in result["top_escape"][:10]:
        lines.append(f"- {row['mutation']}: z_escape {row['z_escape']:.2f} (risk {row['risk_z']})")
    lines += ["", f"*{SECURITY_NOTE}*", ""]
    (outdir / "surveillance_report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote -> {outdir / 'risk_rank.json'} and {outdir / 'surveillance_report.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("score", help="score a user-supplied manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--reference", required=True, help="full Spike FASTA or 223-aa RBD sequence")
    p.add_argument("--outdir", required=True)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("rank", help="rank an existing scores table")
    p.add_argument("--scores", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--outdir", required=True)
    args = parser.parse_args()
    if args.command == "score":
        cmd_score(args)
    else:
        cmd_rank(args)


if __name__ == "__main__":
    main()
