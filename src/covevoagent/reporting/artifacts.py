"""Artifact loading + numeric provenance.

The reporting layer is only allowed to read a fixed set of machine-readable
artifacts produced by the deterministic loop. This module loads them and can
enumerate every number they contain, which is what makes an audit possible.
"""
from __future__ import annotations

import json
import csv
from pathlib import Path
from covevoagent import paths

REPO = Path(__file__).resolve().parents[2]
SURV = paths.output_dir() / "surveillance_loop"
REVIEW = paths.output_dir() / "reviewer_response"


def load_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def flatten_numbers(obj, prefix: str = ""):
    """Return [(json_path, value)] for every number in obj."""
    out = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            out += flatten_numbers(val, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, (list, tuple)):
        for idx, val in enumerate(obj):
            out += flatten_numbers(val, f"{prefix}[{idx}]")
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out.append((prefix, obj))
    return out


class Store:
    """The batch artifacts a report may be written from."""

    def __init__(self, batch_dir: Path, calibration: Path | None = None,
                 replay: Path | None = None, prevalence: Path | None = None):
        self.batch_dir = Path(batch_dir)
        self.risk_rank = load_json(self.batch_dir / "risk_rank.json")
        self.sources: dict[str, Path] = {"risk_rank": self.batch_dir / "risk_rank.json"}

        cal = calibration or (SURV / "g16_default/calibration.json")
        self.calibration = load_json(cal) if Path(cal).exists() else None
        if self.calibration is not None:
            self.sources["calibration"] = Path(cal)

        rep = replay or (SURV / "g16_default/g16_replay_report.json")
        self.replay = load_json(rep) if Path(rep).exists() else None
        if self.replay is not None:
            self.sources["replay"] = Path(rep)

        prev = prevalence or (REVIEW / "r6_prevalence_baseline.json")
        self.prevalence = load_json(prev) if Path(prev).exists() else None
        if self.prevalence is not None:
            self.sources["prevalence"] = Path(prev)

        # G32 audit half: the ingest QC ledger. Without this source the drop counters were
        # invisible to every briefing the system could produce.
        qcp = self.batch_dir / "qc_report.json"
        self.qc = load_json(qcp) if qcp.exists() else None
        if self.qc is not None:
            self.sources["qc"] = qcp

        self.template_report = self.batch_dir / "surveillance_report.md"

    # -- helpers ---------------------------------------------------------
    def mutations(self) -> list[dict]:
        return self.risk_rank.get("all_mutations", [])

    def find(self, mutation: str) -> dict | None:
        for row in self.mutations():
            if str(row.get("mutation", "")).upper() == mutation.upper():
                return row
        return None

    def abstention_targets(self) -> list[str]:
        """Mutations the sources explicitly declare unmeasured (must not be scored)."""
        if not self.prevalence:
            return []
        agg = self.prevalence.get("system_r7", {}).get("aggregate", {})
        return list(agg.get("n_unmeasured", []))

    def batch_window(self) -> tuple[str, str] | None:
        """Collection-date window of this batch, from the manifest (for the coverage verdict)."""
        man = self.batch_dir / "batch_manifest.tsv"
        if not man.exists():
            return None
        dates = []
        with open(man, encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                d = (row.get("collection_date") or "").strip()
                if len(d) >= 10:
                    dates.append(d[:10])
        return (min(dates), max(dates)) if dates else None

    def rel(self, path: Path) -> str:
        try:
            return str(Path(path).relative_to(REPO))
        except ValueError:
            return str(path)
