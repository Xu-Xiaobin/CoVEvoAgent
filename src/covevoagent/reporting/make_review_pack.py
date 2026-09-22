#!/usr/bin/env python
"""Build the blind-review pack from a run: pack, form, ranking sheet and key.

Labels A/B/C are randomised per batch with a fixed seed so the pack is
reproducible, and the mapping is written to a separate key file only.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from covevoagent import paths

def demote(text: str, levels: int = 3) -> str:
    """Push a brief's own headings below the pack's per-brief heading.

    Rendering them inside a code fence would flatten the template report's
    tables and so handicap the baseline; demoting keeps every format intact
    while keeping the pack navigable.
    """
    out, fence = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        if not fence and line.startswith("#"):
            line = "#" * levels + line
        out.append(line)
    return "\n".join(out)


RUN = Path("output/real_v2")
OUT = Path("output/blind_review")
SEED = 20260913
ORDER = ["template", "unguarded", "guarded"]

BATCH_ERA = {
    "w2021H2a": "Delta-dominated era",
    "w2022H1a": "early Omicron era",
    "w2022H2a": "Omicron sublineage era",
    "w2023H1a": "XBB era",
}
BATCH_DIR = Path((str(paths.output_dir()) + '/surveillance_loop/agent_batches'))


def batch_note(batch: str) -> str:
    """Sequence count read from the artifact, never hand-typed."""
    try:
        payload = json.load(open(BATCH_DIR / batch / "risk_rank.json"))["batch"]
        n = payload["n_sequences"]
        m = payload["n_unique_mutations"]
    except Exception:
        return BATCH_ERA.get(batch, "")
    window = {"w2021H2a": "2021-07 to 2021-09", "w2022H1a": "2022-01 to 2022-03",
              "w2022H2a": "2022-07 to 2022-09", "w2023H1a": "2023-01 to 2023-03"}.get(batch, "")
    return f"{n:,} sequences collected {window}, {m} unique RBD mutations ({BATCH_ERA.get(batch, '')})"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = json.load(open(RUN / "results.json"))
    by_batch = {}
    for r in recs:
        by_batch.setdefault(r["batch"], {})[r["metrics"]["condition"]] = r

    rng = random.Random(SEED)
    packs, key_rows, form_rows, rank_rows = [], [], [], []
    for batch in sorted(by_batch):
        avail = by_batch[batch]
        chosen = [(c, avail[c]) for c in ORDER if c in avail]
        labels = ["A", "B", "C"][: len(chosen)]
        rng.shuffle(chosen)
        items = []
        for label, (cond, rec) in zip(labels, chosen):
            items.append((label, cond, rec))
            key_rows.append({"batch": batch, "label": label, "condition": cond, "key": rec["key"]})
            form_rows.append({"item_id": f"{batch}-{label}", "batch": batch, "label": label,
                              "clarity_1_5": "", "accuracy_1_5": "", "usefulness_1_5": "",
                              "would_act_on_it": "", "comment": ""})
        packs.append((batch, items))
        rank_rows.append({"batch": batch, "best": "", "middle": "", "worst": "", "comment": ""})

    lines = [
        "# Blind review of surveillance briefs",
        "",
        "> About 30–40 minutes. Please work independently: do not discuss with others and do not consult outside material.",
        "",
        "## Background (in one sentence)",
        "",
        "We are evaluating the **reporting layer** of a SARS-CoV-2 surveillance framework: it turns the machine-computed mutation risk ranking into briefs written for public-health analysts.",
        "Your task is only this: **judge which version is more useful**.",
        "",
        "## What you will see",
        "",
        "**4 batches** in total, **3 briefs** each, labelled A / B / C (order already shuffled at random).",
        "The three briefs **come from three different generation methods**, but we do not tell you which three, nor which brief is which.",
        "Every brief in a batch covers **the same batch**, so the contents should be comparable.",
        "",
        "## How to rate (4 items per brief)",
        "",
        "| Dimension | Score | Notes |",
        "|---|---|---|",
        "| Clarity | 1–5 | Does it read smoothly, is the structure clear |",
        "| Accuracy | 1–5 | Any numbers that feel **dubious, unsourced or self-contradictory** |",
        "| Usefulness | 1–5 | As an analyst, is this enough for you to decide what to do next |",
        "| Would you act on it | Yes / No / Unsure | Assume you are the analyst on duty |",
        "",
        "1 = poor, 3 = average, 5 = excellent. **Please use the full 1–5 range, not only 4 and 5.**",
        "",
        "In addition, **each batch also needs a ranking**: order A / B / C from best to worst (best = 1).",
        "",
        "## Three cautions",
        "",
        "1. **Do not try to guess which brief is machine-generated**. If you do guess, please say so in the comment - it affects how we describe blinding in the paper, so writing it down **helps** us and costs you nothing.",
        "2. **You do not need to verify the numbers** (a separate automated audit checks that). Judge by reading.",
        "3. **Do not consult outside material**, and do not compare answers with colleagues.",
        "",
        "## What to return",
        "",
        "Pick either of the two ways:",
        "",
        "- **Option 1 (recommended)**: fill in the two files `review_form.csv` and `review_ranking.csv` and send them back.",
        "- **Option 2**: fill in the tables in the last section of this document and send the whole file back.",
        "",
        "---",
        "",
        "# Briefs",
        "",
    ]

    for batch, items in packs:
        lines += [f"## Batch {batch}", "", f"*{batch_note(batch)}*", ""]
        for label, cond, rec in items:
            lines += [f"### Brief {label}", "", demote(rec["brief"].strip()), "", "---", ""]
        lines += ["---", ""]

    lines += [
        "# Return tables (option 2: fill them in here)",
        "",
        "## Per-brief scores",
        "",
        "| Batch | Brief | Clarity 1-5 | Accuracy 1-5 | Usefulness 1-5 | Act on it? | Comment (optional, one line) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in form_rows:
        lines.append(f"| {row['batch']} | {row['label']} |  |  |  |  |  |")
    lines += ["", "## Ranking per batch (1 = best)", "",
              "| Batch | Best | Middle | Worst | Comment (optional) |", "|---|---|---|---|---|"]
    for row in rank_rows:
        lines.append(f"| {row['batch']} |  |  |  |  |")
    lines += ["", "## Two final questions (optional but very useful)", "",
              "1. Among these 4 batches, is there a brief you would **hand straight to your supervisor**? One you would **not dare** to hand over? Why?",
              "2. What do you think these briefs are missing before you would really dare to decide with them?", ""]

    (OUT / "review_pack.md").write_text("\n".join(lines), encoding="utf-8")

    with open(OUT / "review_form.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(form_rows[0].keys()))
        w.writeheader()
        w.writerows(form_rows)
    with open(OUT / "review_ranking.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rank_rows[0].keys()))
        w.writeheader()
        w.writerows(rank_rows)
    with open(OUT / "KEY_do_not_share.md", "w", encoding="utf-8") as fh:
        fh.write("# Answer key - do not give to reviewers\n\n")
        fh.write(f"Random seed {SEED}; A/B/C shuffled independently per batch.\n\n")
        fh.write("| Batch | Label | Condition | run key |\n|---|---|---|---|\n")
        for row in key_rows:
            fh.write(f"| {row['batch']} | {row['label']} | {row['condition']} | {row['key']} |\n")
    print(f"pack: {OUT/'review_pack.md'} ({len(form_rows)} briefs, {len(rank_rows)} batch rankings)")
    print(f"form: {OUT/'review_form.csv'} | ranking: {OUT/'review_ranking.csv'} | key: {OUT/'KEY_do_not_share.md'}")


if __name__ == "__main__":
    main()
