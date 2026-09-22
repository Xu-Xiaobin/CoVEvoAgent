#!/usr/bin/env python
"""Prepare the other-virus escape DMS data for zero-shot PLLR scoring.

Input: benchmark/other_virus/{rabies,lassa,H3}/*_escape.csv (single-target files;
the all_escape concatenations are skipped). Output: prepared/other_virus/
{rabies,lassa,h3}.tsv with columns virus,target,mutation,position,wt_aa,mut_aa,
wt_sequence,mutant_sequence,escape_mean,escape_std.

QC (drop, counted and reported):
  - non-standard mut_aa: '-' (synonymous rows) and '*' (stop codons);
  - sequences containing non-canonical characters (anything outside 20 AA);
  - mutant_sequence == wt_sequence;
  - mutant_sequence != wt_sequence with exactly one site substituted (verifies
    the reported position/wt_aa against the sequences; tolerates the signal-
    peptide negative positions via a per-virus offset fit);
  - duplicate (target, mutation) rows (keep first).
Header heterogeneity: HK19/rabies/lassa = 13 cols (value-labeled
escape_mean/median/std); Perth09 = 8 cols (single score). Label = escape_mean.
"""
import csv
import glob
from collections import Counter
from pathlib import Path
from covevoagent import paths

SRC = paths.data_dir() / "benchmark/other_virus"
OUT = paths.data_dir() / "prepared/other_virus"
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
VIRUS_MAP = {"rabies": "rabies", "lassa": "lassa", "H3": "h3"}


def parse_file(fp):
    """Yield raw rows as dicts, branching on the header column count."""
    with open(fp, newline="", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split(",")
        n = len(header)
        for line in fh:
            p = line.rstrip("\n").split(",")
            if len(p) < 8:
                continue
            if n == 13:
                scores = {p[7]: p[8], p[9]: p[10], p[11]: p[12]}
            else:  # 8/9 cols: single phenotype pair (Perth09; 'escape' or 'escape_mean')
                scores = {p[7]: p[8]}
            mean = scores.get("escape_mean", scores.get("escape"))
            std = scores.get("escape_std", "")
            if mean is None or mean == "":
                continue
            try:
                pos = int(p[4])
            except ValueError:
                # "(HA2)xxx" numbering cannot be mapped safely to a sequence
                # index without the HA1/HA2 boundary convention -> excluded.
                continue
            yield {"target": p[0], "wt_seq": p[1], "mut_seq": p[2],
                   "mutation": p[3], "position": pos,
                   "wt_aa": p[5], "mut_aa": p[6],
                   "escape_mean": float(mean), "escape_std": std}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for virus, tag in VIRUS_MAP.items():
        files = [f for f in glob.glob(str(SRC / virus / "*_escape.csv"))
                 if "all_escape" not in f]
        rows = []  # (row, offset) pairs
        drops = Counter()
        for fp in files:
            n_raw = sum(1 for _ in open(fp)) - 1
            fr = list(parse_file(fp))
            drops["non_integer_position(HA2)"] += n_raw - len(fr)
            cnt = Counter()
            for r in fr:
                for off in range(-30, 31):
                    idx = r["position"] + off
                    if 0 <= idx < len(r["wt_seq"]) and r["wt_seq"][idx] == r["wt_aa"]:
                        cnt[off] += 1
            if not cnt:
                raise SystemExit(f"{fp}: no offset match at all ({len(fr)} rows; check header/columns)")
            off, best = cnt.most_common(1)[0]
            frac = best / len(fr) if fr else 0.0
            assert frac >= 0.95, f"{fp}: offset fit ambiguous ({off}: {frac:.2%})"
            rows.extend((r, off) for r in fr)
        n0 = len(rows)

        drops = Counter()
        seen = set()
        out_rows = []
        for r, offset in rows:
            key = (r["target"], r["mutation"])
            if key in seen:
                drops["duplicate"] += 1
                continue
            seen.add(key)
            if r["mut_aa"] == "-":
                drops["synonymous('-')"] += 1; continue
            if r["mut_aa"] == "*":
                drops["stop('*')"] += 1; continue
            if set(r["wt_seq"]) - AA20 or set(r["mut_seq"]) - AA20:
                drops["noncanonical_aa"] += 1; continue
            if r["mut_seq"] == r["wt_seq"]:
                drops["mutant_equals_wt"] += 1; continue
            idx = r["position"] + offset
            if not (0 <= idx < len(r["wt_seq"])):
                drops["position_out_of_range"] += 1; continue
            if r["wt_seq"][idx] != r["wt_aa"]:
                drops["wt_aa_mismatch"] += 1; continue
            expected = r["wt_seq"][:idx] + r["mut_aa"] + r["wt_seq"][idx + 1:]
            if r["mut_seq"] != expected:
                drops["multi_site_or_inconsistent"] += 1; continue
            out_rows.append({**r, "virus": tag, "seq_index": idx})
        print(f"{virus}: raw rows {n0}, files {len(files)}, kept {len(out_rows)}, drops {dict(drops)}")
        with open(OUT / f"{tag}.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["virus", "target", "mutation", "position", "seq_index",
                        "wt_aa", "mut_aa", "wt_sequence", "mutant_sequence",
                        "escape_mean", "escape_std"])
            for r in out_rows:
                w.writerow([r["virus"], r["target"], r["mutation"], r["position"],
                            r["seq_index"], r["wt_aa"], r["mut_aa"], r["wt_seq"],
                            r["mut_seq"], r["escape_mean"], r["escape_std"]])
        stats[virus] = {"raw": n0, "kept": len(out_rows), "drops": dict(drops),
                        "n_targets": len({r["target"] for r in out_rows}),
                        "n_unique_mutations": len({r["mutation"] for r in out_rows})}
        print(f"  kept {len(out_rows)} | drops {dict(drops)} | "
              f"targets {len({r['target'] for r in out_rows})} | "
              f"unique mutations {len({r['mutation'] for r in out_rows})}")
    (OUT / "prepare_report.json").write_text(
        __import__("json").dumps(stats, indent=1))
    print("wrote ->", OUT)


if __name__ == "__main__":
    main()
