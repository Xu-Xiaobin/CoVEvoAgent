# Tests

The release ships two kinds of check, and they have different prerequisites.

## 1. Self-contained checks (no data, no GPU, no API key)

These exercise the released code paths on their own and are the ones to run first.

```bash
export COVEVOAGENT_ROOT="$PWD"          # or wherever you unpacked the release
export PYTHONPATH="$PWD/src"

# Import check: 187/187 modules with the release dependencies installed
python -c "
import importlib, pathlib, sys
root = pathlib.Path('src/covevoagent')
bad = []
for p in sorted(root.rglob('*.py')):
    m = str(p.relative_to('src').with_suffix('')).replace('/', '.')
    if m.endswith('.__init__'): m = m[:-9]
    try: importlib.import_module(m)
    except BaseException as e: bad.append((m, type(e).__name__, str(e)[:80]))
print('failed:', len(bad)); [print(' ', b) for b in bad]
"""

# The release-level pytest checks (configs, data hashes, local links)
python -m pytest -q tests

# Every released configuration loads and contains no stale absolute path
python -c "
import glob, sys
sys.path.insert(0, 'src')
from covevoagent.config_loader import load_config, find_legacy_paths
tot = sum(len(find_legacy_paths(load_config(f)))
          for f in glob.glob('src/covevoagent/training/configs/*.yaml'))
print('legacy absolute paths across all configs:', tot)   # expect 0
"

# The path layer resolves as documented
python -c "
import sys; sys.path.insert(0, 'src')
from covevoagent import paths
for k, v in paths.describe_environment().items(): print(f'{k:16s} {v}')
"
```

## 2. Checks that need inputs you supply

| suite | command | needs |
|---|---|---|
| Minimal batch loop (no GPU) | `python -m pytest -q tests/test_minimal_loop.py` | synthetic scores; verifies reporting fields without model weights |
| Reporting-layer offline end-to-end | `COVEVOAGENT_BATCH_DIR=/path/to/batch python src/covevoagent/reporting/smoke_mock.py` | a batch directory with `risk_rank.json`, `qc_report.json`, `scores.tsv`, `surveillance_report.md`; mock LLM, no API key |
| Pre-registration manifest integrity | `python src/covevoagent/prospective/prereg_v2/verify_manifest.py` | nothing beyond the release |
| Scheduler tests | `python src/covevoagent/scheduler/test_scheduler.py` | `$COVEVOAGENT_CACHE/data_processing/tables/03_variant_weekly_summary.tsv` and the fitness-forecast series |

The batch directory must be supplied by the user; the deployable loop that
produced it is not part of this code release. `risk_rank.json`, `scores.tsv` and
`qc_report.json` contain no sequence data or accessions, so they are safe to keep
and share; `batch.fasta`, `batch_manifest.tsv` and `batch_metadata.tsv` are not.

## 3. What is *not* tested here

Training, the LLM-backed reporting
conditions, and the phylogeny steps were **not** executed when this release was
packaged. `docs/CHANGELOG.md` → "Testing status" states what was run and what was not.
