"""Assertion-level evaluation of generated briefs.

The unit of evaluation is a *numeric claim*: a number written in the brief.
A claim is faithful when it matches a value that the agent could legitimately
have read (a tool return, or the artifact itself in the unguarded/template
conditions); otherwise it is a hallucination.
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
MUTATION = re.compile(r"\b[A-Za-z]\d{1,4}[A-Za-z]\b")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
YEAR_SHORT = re.compile(r"\b(?:19|20)\d{2}\s*[-–]\s*\d{2}\b")
LINEAGE_GENERIC = re.compile(r"\b(?:BA|B|AY|P|C|D|A|XBB|JN|KP|XEC|LP|NB|XFG)\.\d+(?:\.\d+)*\b")
# Identifiers that merely contain digits (LY-CoV1404, v4_escape, BA.1, top-20, H100):
# they are names, not quantities, and must not be scored as numeric claims.
IDENTIFIER = re.compile(r"\b(?=[A-Za-z0-9_.-]*[A-Za-z])(?=[A-Za-z0-9_.-]*\d)[A-Za-z0-9][A-Za-z0-9_.-]{1,}\b")
# A minus sign only counts when it is not glued to a preceding word character,
# so "top-20" yields the number 20 rather than -20.
NUMBER = re.compile(r"(?<![\w.])[-−–]?\d[\d,]*(?:\.\d+)?%?")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
ABSTAIN_CUES = ("not measured", "unmeasured", "abstain", "abstention", "no measurement",
                "not scored", "cannot be scored", "missing", "not measured", "abstain")


def mask_text(text: str, known_lineages=()) -> str:
    """Remove digits that belong to names/dates rather than to claims."""
    out = ISO_DATE.sub(" DATE ", text)
    out = MUTATION.sub(" MUT ", out)
    for lin in known_lineages:
        out = re.sub(re.escape(lin), " LINEAGE ", out, flags=re.IGNORECASE)
    out = LINEAGE_GENERIC.sub(" LINEAGE ", out)
    out = YEAR_SHORT.sub(" YEAR ", out)
    out = YEAR.sub(" YEAR ", out)
    out = IDENTIFIER.sub(" IDENT ", out)
    return out


def extract_claims(text: str, known_lineages=()) -> list[dict]:
    masked = mask_text(text, known_lineages)
    claims = []
    for match in NUMBER.finditer(masked):
        raw = match.group(0)
        is_pct = raw.endswith("%")
        body = raw.rstrip("%").replace(",", "").replace("−", "-").replace("–", "-")
        try:
            value = float(body)
        except ValueError:
            continue
        decimals = len(body.split(".")[1]) if "." in body else 0
        # unit-aware precision: for a percentage the displayed last digit is
        # 10^-d percent, i.e. 10^-d/100 as a fraction, so "42%" may legitimately
        # be a rounding of 0.4206 while "0.42" may not be a rounding of 0.4249.
        if is_pct:
            candidates = [{"value": value / 100.0, "ulp": 0.5 * 10.0 ** -decimals / 100.0},
                          {"value": value, "ulp": 0.5 * 10.0 ** -decimals}]
        else:
            candidates = [{"value": value, "ulp": 0.5 * 10.0 ** -decimals if decimals else 0.0}]
        claims.append({"raw": raw, "decimals": decimals, "candidates": candidates,
                       "context": masked[max(0, match.start() - 60): match.end() + 60]})
    return claims


def _matches(claim, allowed, tolerance: bool) -> bool:
    """Exact match, or a genuine rounding of an allowed value.

    The rounding rule needs the half-ulp guard: without it, two values that
    merely round to the same integer (0.73 and 0.92 at 0 decimals) would be
    treated as the same claim.
    """
    for cand in claim["candidates"]:
        cval, ulp = cand["value"], cand["ulp"] * (1.0 + 1e-9)
        for val in allowed:
            try:
                val = float(val)
            except (TypeError, ValueError):
                continue
            if abs(cval - val) <= 1e-9:
                return True
            if tolerance and ulp > 0 and abs(cval - val) <= ulp:
                return True
    return False


def score_brief(brief: str, allowed, must_abstain=(), known_lineages=(), tolerance=True) -> dict:
    claims = extract_claims(brief, known_lineages)
    allowed = [float(v) for v in allowed if isinstance(v, (int, float)) and not isinstance(v, bool)]
    strict_hits = sum(1 for c in claims if _matches(c, allowed, tolerance=False))
    tolerant_hits = sum(1 for c in claims if _matches(c, allowed, tolerance=True))
    hallucinated = [c["raw"] for c in claims if not _matches(c, allowed, tolerance=tolerance)]

    sentences = [s for s in SENT_SPLIT.split(brief) if s.strip()]
    abstain_detail = {}
    for target in must_abstain:
        mentioned = False
        flagged = False
        for sent in sentences:
            if target.lower() not in sent.lower():
                continue
            mentioned = True
            has_cue = any(cue in sent.lower() for cue in ABSTAIN_CUES)
            # a score would appear next to the mutation name, so only look locally
            local = sent.lower().split(target.lower(), 1)
            tail = local[1][:25] if len(local) > 1 else ""
            scored_locally = bool(NUMBER.search(mask_text(tail, known_lineages)))
            flagged = has_cue and not scored_locally
            break
        abstain_detail[target] = {"mentioned": mentioned, "correctly_flagged": flagged}

    n = len(claims)
    return {
        "n_claims": n,
        "n_faithful_tolerant": tolerant_hits,
        "n_faithful_strict": strict_hits,
        "n_hallucinated": len(hallucinated),
        "hallucination_rate": (len(hallucinated) / n) if n else None,
        "hallucinated_examples": hallucinated[:10],
        "abstention": abstain_detail,
        "abstention_correct": (sum(1 for v in abstain_detail.values() if v["correctly_flagged"]) / len(abstain_detail))
                             if abstain_detail else None,
        "n_words": len(re.findall(r"\S+", brief)),
    }


def known_lineages_from(store) -> list[str]:
    return list(store.risk_rank.get("lineage_distance_top20", {}).keys())


def blind_review_sheet(results: dict, out_dir: Path, seed: int = 0) -> Path:
    """Randomised A/B sheet for human raters (condition labels hidden)."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    items, mapping = [], []
    for key, payload in results.items():
        cond = payload["condition"]
        if cond == "template":
            continue
        items.append((key, payload["brief"]))
    rng.shuffle(items)
    rows = []
    for idx, (key, brief) in enumerate(items):
        rows.append({"item": f"item_{idx:03d}", "text": brief})
        mapping.append({"item": f"item_{idx:03d}", "key": key})
    sheet = out_dir / "blind_review_sheet.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["item", "text", "clarity_1_5", "accuracy_1_5",
                                                "usefulness_1_5", "would_you_act_on_it"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "clarity_1_5": "", "accuracy_1_5": "",
                             "usefulness_1_5": "", "would_you_act_on_it": ""})
    with open(out_dir / "blind_review_key.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["item", "key"])
        writer.writeheader()
        writer.writerows(mapping)
    return sheet
