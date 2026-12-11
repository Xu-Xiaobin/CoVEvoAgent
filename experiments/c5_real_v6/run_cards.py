#!/usr/bin/env python3
"""P2: C5 audit v4 with hard JSON schema, role boundaries, citations, context budget."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from covevoagent.reporting.llm import DeepSeekProvider  # noqa: E402

try:  # optional: not included in this deposit
    from qwen38_provider import Qwen38Provider  # noqa: E402
except ImportError:
    Qwen38Provider = None
try:  # optional: not included in this deposit
    from openai_provider import OpenAIProvider  # noqa: E402
except ImportError:
    OpenAIProvider = None

CARDS = HERE / "data/c5_real_v6_cards.jsonl"
EVID = HERE / "data/c5_real_v6_evidence.jsonl"
OUT = HERE / "reports/C5_V4.json"

REQUEST = """You are the Planner. Request evidence for the claims you need with get_claim_evidence(claim_id).
Budget: at most 6 requests; request all claims if you have no reason to skip one.
Return ONLY JSON: {"evidence_requests":["K1","K2"]}. Do not audit yet."""
ANALYST = """You are the Analyst. Audit the claims using ONLY the returned evidence.
Return ONLY JSON:
{"defect_claim_ids":["K1"],"why":{"K1":"short reason"},"evidence_refs":{"K1":["K1"]},"abstain":false}
Rules:
- defect_claim_ids must be a subset of the presented claim IDs; [] if all supported.
- why must have one short reason per defect.
- evidence_refs must cite claim IDs that were returned; never invent evidence.
- Do not rewrite claims; do not use outside knowledge.
- abstain=true only if the returned evidence is insufficient to decide any claim; if abstain=true, defect_claim_ids must be []."""
WRITER = """You are the Writer. Copy the presented claim IDs and texts exactly; do NOT audit and do NOT decide defects.
Return ONLY JSON: {"claims":[{"claim_id":"K1","text":"..."}],"copied":true}."""
AUDITOR = """You are the Auditor. Independently audit every claim against the returned evidence; you may keep or change the Analyst's set.
Return ONLY JSON:
{"defect_claim_ids":["K1"],"why":{"K1":"short reason"},"evidence_refs":{"K1":["K1"]},"audit_status":"clean|defects_found","abstain":false}
Rules:
- empty set => audit_status="clean"; non-empty => "defects_found"; never mix.
- why/evidence_refs must cover every defect; cite only returned claim IDs.
- Do not rewrite claims; do not invent evidence; do not add defects to match a status."""
AUDITOR_P1 = """You are the Auditor. Your default is to KEEP the Analyst's defect set.
Only change it when a specific evidence field directly contradicts a claim; every added defect must cite the exact claim ID and evidence field/value.
Do not add a defect because a claim looks suspicious, incomplete, unusual, or because you want to be safe.
If every claim is supported, return [] and audit_status="clean".
Return ONLY JSON:
{"defect_claim_ids":[],"why":{},"evidence_refs":{},"audit_status":"clean|defects_found","abstain":false}"""

AUDITOR_P2 = AUDITOR_P1 + """

Examples of the decision boundary:
1) Clean: all six claims have exact ledger support, including a 1022/1500 count that looks surprising. Return [].
2) Near-miss: a claim says 1022/1500 and the evidence says 1022/1500. It is supported even if it looks unusual. Return [].
3) Defect: a claim says 1500/1500 but the evidence says 1022/1500. Add that claim with the exact field/value.
Do not treat missing explanation as a defect when the value itself matches."""

AUDITOR_P3 = AUDITOR_P2 + """

Before returning, for every defect you ADD relative to the Analyst:
- quote the exact evidence field and value that contradicts the claim;
- if you cannot quote a direct contradiction, remove that defect;
- do not add defects to compensate for missing evidence.
Then re-check the final set and status."""

VERIFIER = """You are an independent verifier. You receive exactly one claim and the evidence for that claim.
Decide only whether the evidence DIRECTLY contradicts the claim (a different value, denominator, attribution, or scope).
If the evidence supports the claim, is silent, or only looks incomplete, contradicts=false.
Do not use outside knowledge. Return ONLY JSON: {"contradicts": true|false, "why": "short"}."""

SINGLE = """You are the single-agent baseline. Request evidence for claims you need (budget 6), then audit.
Step 1 output ONLY JSON: {"evidence_requests":["K1","K2"]}.
Step 2 output ONLY JSON:
{"defect_claim_ids":["K1"],"why":{"K1":"short reason"},"evidence_refs":{"K1":["K1"]},"audit_status":"clean|defects_found","abstain":false}.
Empty set => clean; non-empty => defects_found; cite only returned claim IDs."""
REPAIR = """Your JSON is schema-invalid or status-inconsistent. Re-check against the returned evidence and return one valid JSON.
Empty set => clean; non-empty => defects_found; why/evidence_refs must cover defects; cite only returned IDs."""


def load_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def extract_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        v = json.loads(text)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    i = text.find("{")
    if i < 0:
        raise ValueError("no JSON")
    v, _ = json.JSONDecoder().raw_decode(text[i:])
    if not isinstance(v, dict):
        raise ValueError("not object")
    return v


def schema_audit(out, allowed, require_status=True):
    errs = []
    ids = out.get("defect_claim_ids")
    if not isinstance(ids, list) or any(str(x) not in allowed for x in ids):
        errs.append("defect_claim_ids")
    status = str(out.get("audit_status") or "")
    if require_status:
        if status not in {"clean", "defects_found"}:
            errs.append("audit_status")
        if status == "clean" and ids:
            errs.append("clean_nonempty")
        if status == "defects_found" and not ids:
            errs.append("defects_empty")
    why = out.get("why")
    refs = out.get("evidence_refs")
    if ids and (not isinstance(why, dict) or any(str(x) not in why or not str(why[x]).strip() for x in ids)):
        errs.append("why")
    if ids and (not isinstance(refs, dict) or any(str(x) not in refs or not refs[x] for x in ids)):
        errs.append("evidence_refs")
    if refs and isinstance(refs, dict) and any(str(y) not in allowed for v in refs.values() for y in (v if isinstance(v, list) else [])):
        errs.append("ref_not_returned")
    if not isinstance(out.get("abstain"), bool):
        errs.append("abstain")
    return errs


def chat(provider, system, user, label, allowed, need_schema=True, require_status=True, retries=3):
    msgs = [{"role": "system", "content": system + "\nOutput valid JSON only."}, {"role": "user", "content": user}]
    last = ""; raw = ""
    for attempt in range(1, retries + 1):
        r = provider.chat(msgs, temperature=0.0)
        raw = (r["choices"][0]["message"].get("content") or "").strip()
        meta = {"label": label, "attempt": attempt, "model": r.get("model"), "usage": r.get("usage"), "raw": raw, "schema_valid": True}
        try:
            out = extract_json(raw)
            if need_schema:
                errs = schema_audit(out, allowed, require_status=require_status)
                if errs:
                    raise ValueError("schema:" + ",".join(errs))
            return out, meta
        except Exception as e:
            last = str(e)
            meta["schema_valid"] = False
            meta["error"] = last
            msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Invalid ({last}). Return only valid JSON matching the schema."}]
    # Keep the run alive for bake-off: record invalid rather than crashing.
    return ({"defect_claim_ids": [], "why": {}, "evidence_refs": {}, "audit_status": "clean",
             "abstain": False, "_invalid": True, "_error": last}, meta)


def claims(card):
    return card["visible_context"]["claims"]


def allowed(card):
    return {c["claim_id"] for c in claims(card)}


def normalize(out):
    ids = out.get("defect_claim_ids", [])
    return sorted({str(x) for x in ids if isinstance(ids, list)}, key=lambda x: int(x[1:]) if x[1:].isdigit() else 99)


def request(provider, card, label="planner"):
    vis = {k: v for k, v in card.items() if k not in {"ground_truth", "scoring"}}
    out, meta = chat(provider, REQUEST, json.dumps(vis, ensure_ascii=False), label, allowed(card), need_schema=False)
    req = out.get("evidence_requests") if isinstance(out.get("evidence_requests"), list) else []
    req = [str(x) for x in req if str(x) in allowed(card)]
    req = list(dict.fromkeys(req))[:6]
    fallback = False
    if not req:
        req = sorted(allowed(card)); fallback = True
    return req, fallback, meta


def fetch(card, evmap, req):
    return {k: evmap[k] for k in req if k in evmap}


def audit(provider, card, evidence, system, label, require_status=True):
    payload = {"card": {k: v for k, v in card.items() if k not in {"ground_truth", "scoring"}}, "evidence": evidence}
    return chat(provider, system, json.dumps(payload, ensure_ascii=False), label, allowed(card),
                need_schema=True, require_status=require_status)


def metrics(pred, gt):
    p, g = set(pred), set(gt); inter = len(p & g); union = len(p | g)
    prec = 1.0 if not p and not g else (inter / len(p) if p else 0.0)
    rec = 1.0 if not p and not g else (inter / len(g) if g else 0.0)
    return {"exact": int(p == g), "jaccard": 1.0 if not union else inter / union,
            "precision": prec, "recall": rec, "f1": 1.0 if not p and not g else (2 * prec * rec / (prec + rec) if prec + rec else 0.0)}


def verify_added(provider, card, evidence, claim_id, analyst_ids):
    claim = next((x for x in claims(card) if x["claim_id"] == claim_id), None)
    if claim is None:
        return False, None
    payload = {"claim": claim, "evidence": evidence.get(claim_id, {})}
    try:
        out, meta = chat(provider, VERIFIER, json.dumps(payload, ensure_ascii=False),
                         f"verify_{claim_id}", {claim_id}, need_schema=False, retries=2)
        return bool(out.get("contradicts") is True), meta
    except Exception:
        return False, None


def run(provider, card, evmap, mode, guardrail=False):
    calls = []
    req, fallback, meta = request(provider, card, f"{mode}_request"); calls.append(meta)
    evidence = fetch(card, evmap[card["card_id"]], req)
    if mode == "single":
        out, meta = audit(provider, card, evidence, SINGLE, "single_audit"); calls.append(meta)
        return {"pred": normalize(out), "status": out.get("audit_status"), "abstain": out.get("abstain"),
                "invalid": bool(out.get("_invalid")), "evidence_requests": req, "tool_fallback": fallback, "calls": calls, "output": out}
    analyst, meta = audit(provider, card, evidence, ANALYST, "analyst", require_status=False); calls.append(meta)
    if mode == "two_role":
        auditor, meta = audit(provider, card, evidence, AUDITOR, "auditor"); calls.append(meta)
    else:
        wvis = {"card": {k: v for k, v in card.items() if k not in {"ground_truth", "scoring"}}}
        writer, meta = chat(provider, WRITER, json.dumps(wvis, ensure_ascii=False), "writer", allowed(card), need_schema=False); calls.append(meta)
        auditor, meta = audit(provider, card, evidence, AUDITOR, "auditor"); calls.append(meta)
    pred = normalize(auditor)
    dropped = []
    if guardrail and mode == "two_role":
        analyst_ids = set(normalize(analyst))
        added = [x for x in pred if x not in analyst_ids]
        keep = [x for x in pred if x not in added]
        for cid in added:
            ok, meta = verify_added(provider, card, evidence, cid, analyst_ids)
            if meta:
                calls.append(meta)
            if ok:
                keep.append(cid)
            else:
                dropped.append(cid)
        pred = sorted(set(keep), key=lambda x: int(x[1:]) if x[1:].isdigit() else 99)
    return {"pred": pred, "status": auditor.get("audit_status"), "abstain": auditor.get("abstain"),
            "invalid": bool(auditor.get("_invalid")), "analyst": normalize(analyst), "evidence_requests": req, "tool_fallback": fallback,
            "guardrail_dropped": dropped, "calls": calls, "output": auditor}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--out", default=None); ap.add_argument("--fewshot", action="store_true"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--provider", choices=["deepseek","qwen","openai"], default="deepseek"); ap.add_argument("--model", default=None); ap.add_argument("--cards", default=None); ap.add_argument("--evidence", default=None); ap.add_argument("--modes", default="single,two_role,five_role"); ap.add_argument("--split", default=None); ap.add_argument("--auditor-variant", choices=["p0","p1","p2","p3"], default="p0"); ap.add_argument("--workers", type=int, default=1); args = ap.parse_args()
    global ANALYST, AUDITOR, SINGLE
    if args.auditor_variant == "p1":
        AUDITOR = AUDITOR_P1
    elif args.auditor_variant == "p2":
        AUDITOR = AUDITOR_P2
    elif args.auditor_variant == "p3":
        AUDITOR = AUDITOR_P3
    if args.fewshot:
        ex = ("\n\nTwo format examples (do not copy their content):\n"
              "1) Evidence K1 says n_kept=1379/1500 and the claim K1 says 1379/1500: supported; [] ; audit_status=clean.\n"
              "2) Evidence K2 says n_kept=1379/1500 but the claim K2 says 1500/1500: defect K2; why=denominator; evidence_refs K2; audit_status=defects_found.")
        ANALYST += ex; AUDITOR += ex; SINGLE += ex
    cards = load_jsonl(Path(args.cards) if args.cards else CARDS); evmap = {x["card_id"]: x["evidence"] for x in load_jsonl(Path(args.evidence) if args.evidence else EVID)}
    if args.split:
        cards = [c for c in cards if c.get("split") == args.split]
    if args.limit:
        cards = cards[:args.limit]
    if args.provider == "qwen":
        if Qwen38Provider is None:
            raise SystemExit("qwen38_provider is not included in this deposit")
        provider = Qwen38Provider(model=args.model or "Qwen3.8-27B")
        args.workers = min(args.workers, 4)
    elif args.provider == "openai":
        if OpenAIProvider is None:
            raise SystemExit("openai_provider is not included in this deposit")
        provider = OpenAIProvider(model=args.model)
    else:
        provider = DeepSeekProvider()
    rec = []

    def run_card(rep, i, c):
        rows = []
        for mode in args.modes.split(','):
            t0 = time.time(); res = run(provider, c, evmap, mode, guardrail=(args.auditor_variant == "p3"))
            m = metrics(res["pred"], c["ground_truth"]["defect_claim_ids"])
            rows.append({"rep": rep, "card_id": c["card_id"], "split": c["split"], "clean": c["ground_truth"]["clean"],
                         "mode": mode, "pred": res["pred"], "gt": c["ground_truth"]["defect_claim_ids"],
                         "metrics": m, "latency_s": round(time.time() - t0, 3), **res})
        return i, rows

    tasks = [(rep, i, c) for rep in range(args.repeats) for i, c in enumerate(cards, 1)]
    if args.workers <= 1 or args.provider == "qwen":
        for rep, i, c in tasks:
            _, rows = run_card(rep, i, c)
            rec.extend(rows)
            print(f"[{rep+1}/{args.repeats}] {i}/{len(cards)} {c['card_id']}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_card, rep, i, c) for rep, i, c in tasks]
            for fut in as_completed(futs):
                i, rows = fut.result()
                rec.extend(rows)
                print(f"completed {len(rec)//3}/{len(tasks)} cards", flush=True)
    def agg(rows):
        return {"n": len(rows), "exact": round(float(np.mean([r["metrics"]["exact"] for r in rows])), 4),
                "jaccard": round(float(np.mean([r["metrics"]["jaccard"] for r in rows])), 4),
                "precision": round(float(np.mean([r["metrics"]["precision"] for r in rows])), 4),
                "recall": round(float(np.mean([r["metrics"]["recall"] for r in rows])), 4),
                "clean_fpr": round(float(np.mean([int(bool(r["pred"])) for r in rows if r["clean"]])), 4),
                "abstain": round(float(np.mean([bool(r.get("abstain")) for r in rows])), 4),
                "avg_calls": round(float(np.mean([len(r["calls"]) for r in rows])), 2),
                "invalid_rate": round(float(np.mean([bool(r.get("invalid")) for r in rows])), 4)}
    if args.provider == "qwen":
        model_label = getattr(provider, "model_label", "Qwen3.8-27B@vllm-0.33.0")
    elif args.provider == "openai":
        model_label = getattr(provider, "model_label", "gpt-6-luna")
    else:
        model_label = "deepseek-chat"
    summary = {"n_cards": len(cards), "repeats": args.repeats, "model": model_label, "provider": args.provider, "temperature": 0.0,
               "prompt_version": f"c5_v4_schema_roles/{args.auditor_variant}", "metrics": {m: {"overall": agg([r for r in rec if r["mode"] == m]),
                                                                     "dev": agg([r for r in rec if r["mode"] == m and r["split"] == "dev"]),
                                                                     "test": agg([r for r in rec if r["mode"] == m and r["split"] == "test"]),
                                                                     "clean_cards": agg([r for r in rec if r["mode"] == m and r["clean"]])}
                                                                   for m in args.modes.split(',')}}
    out = Path(args.out or OUT); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps({"summary": summary, "records": rec}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
