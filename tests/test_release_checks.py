"""Release-level checks that do not need model weights, data, GPU or API keys."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_all_released_configs_load_without_absolute_paths() -> None:
    configs = sorted((ROOT / "src/covevoagent/training/configs").glob("*.yaml"))
    assert len(configs) == 20
    for cfg in configs:
        text = cfg.read_text(encoding="utf-8")
        assert "/mnt/" not in text, cfg
        assert "/home/" not in text, cfg
        yaml.safe_load(text)


def test_prepared_data_hashes_match_its_readme() -> None:
    readme = (ROOT / "data/prepared/README.md").read_text(encoding="utf-8")
    block = readme.split("## SHA-256", 1)[1].split("```", 2)[1]
    checked = 0
    for line in block.strip().splitlines():
        match = re.match(r"([0-9a-f]{64})\s+(\S+)", line)
        if not match:
            continue
        expected, rel = match.groups()
        path = ROOT / "data/prepared" / rel
        assert path.exists(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
        checked += 1
    assert checked == 10
    tables = list((ROOT / "data/prepared").rglob("*.tsv"))
    # 11 shipped; 16 after the five Zenodo train tables are unpacked at the clone root.
    assert len(tables) in (11, 16), len(tables)


def test_local_markdown_links_resolve() -> None:
    files = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    for path in files:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            assert (path.parent / target.split("#", 1)[0]).resolve().exists(), (path, target)


def test_citation_points_at_the_published_v11_deposit() -> None:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["version"] == "1.1.0"
    assert "24934326" in citation["doi"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "CoVEvoAgent_v1.1.0_files.zip" in readme
