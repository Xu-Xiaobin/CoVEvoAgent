#!/usr/bin/env python
"""Offline end-to-end check of the harness (no API key needed).

Runs the mock provider, which deliberately emits one number that no tool
returned; the faithfulness metric must catch exactly that number.
"""
import os
import subprocess
import sys
from pathlib import Path
from covevoagent import paths

HERE = Path(__file__).resolve().parent
BATCH = Path(os.environ.get("COVEVOAGENT_BATCH_DIR",
                            paths.output_dir() / "agent_batches/smoke"))

if __name__ == "__main__":
    sys.exit(subprocess.call([sys.executable, str(HERE / "run_experiment.py"),
                              "--provider", "mock", "--batch-dir", BATCH,
                              "--out", "smoke_mock"]))
