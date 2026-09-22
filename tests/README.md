# Tests

The release ships two kinds of check, and they have different prerequisites.

## 1. Self-contained checks (no data, no GPU, no API key)

These exercise the released code paths on their own and are the ones to run first.

```bash
export COVEVOAGENT_ROOT="$PWD"          # or wherever you unpacked the release
export PYTHONPATH="$PWD/src"

# Every module in the package imports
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
"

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
| Reporting-layer regression (6 checks) | `python src/covevoagent/reporting/tests_regression.py` | a batch directory containing `risk_rank.json`, `qc_report.json`, `scores.tsv`, `surveillance_report.md` under `$COVEVOAGENT_OUTPUT/surveillance_loop/smoke/batch/` |
| Reporting-layer offline end-to-end | `python src/covevoagent/reporting/smoke_mock.py` | the same batch directory; runs a mock LLM, so no API key |
| Pre-registration manifest integrity | `python src/covevoagent/prospective/prereg_v2/verify_manifest.py` | nothing beyond the release |
| Scheduler tests | `python src/covevoagent/scheduler/test_scheduler.py` | `$COVEVOAGENT_CACHE/data_processing/tables/03_variant_weekly_summary.tsv` and the fitness-forecast series |
| Declared-policy probes | `python src/covevoagent/orchestration/test_declared_policies.py` | a produced `risk_rank.json` |
| Panel-data regeneration | `python manuscript/figures/data/v3_panels/build_panels.py` | the upstream result JSONs the panel manifest names |

The batch directory can be produced by the loop itself once you have a GISAID
batch — see `docs/USAGE.md`. `risk_rank.json`, `scores.tsv` and `qc_report.json`
contain no sequence data or accessions, so they are safe to keep and share;
`batch.fasta`, `batch_manifest.tsv` and `batch_metadata.tsv` are not.

## 3. What is *not* tested here

Training, the deployment loop on a real batch, the LLM-backed reporting
conditions, and the phylogeny steps were **not** executed when this release was
packaged. `docs/TESTS_AND_LIMITATIONS.md` states exactly what was run and what
was not, and lists the known limitations of the method itself.
