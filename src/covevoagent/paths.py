"""Central path resolution for CoVEvoAgent.

Nothing in this package hard-codes a machine-specific location. Every directory a
script needs is resolved here, in this order:

1. an explicit environment variable, if set;
2. a sensible default derived from the repository root.

Recognised environment variables
--------------------------------
============================  ==========================  ==========================================
variable                      default                     what lives there
============================  ==========================  ==========================================
``COVEVOAGENT_ROOT``           repository root             everything below, unless overridden
``COVEVOAGENT_DATA``           ``<root>/data``             datasets you prepared or downloaded
``COVEVOAGENT_MODELS``         ``<root>/models``           ESM2 base weights and trained adapters
``COVEVOAGENT_OUTPUT``         ``<root>/output``           run outputs (logs, JSON, checkpoints)
``COVEVOAGENT_CACHE``          ``<root>/.cache``           large intermediates you can delete freely
``COVEVOAGENT_ESM2``           ``<models>/esm2_t33_650M_UR50D``   the backbone weights
``COVEVOAGENT_HEADS``          unset                       the two supervised head bundles, downloaded
                                                          separately (60.4 MB + 107.9 MB; see README
                                                          "Large files to download")
============================  ==========================  ==========================================

Set ``COVEVOAGENT_ROOT`` first if you keep the data and outputs on a different
volume, for example::

    export COVEVOAGENT_ROOT=/scratch/covevoagent
    export COVEVOAGENT_MODELS=/scratch/hf            # where ESM2-650M lives
    export COVEVOAGENT_DATA=/scratch/covevoagent/data
    export COVEVOAGENT_HEADS=~/covevoagent_heads     # the downloaded head bundles

``COVEVOAGENT_HEADS`` is read by :func:`covevoagent.models.model.resolve_head_path`,
not by anything in this module: the head bundles are not shipped in the repository
(they exceed GitHub's per-file size limit), so every script that needs one looks
next to the adapter first and then in this directory.

Inputs default to read-only. Outputs are written under ``COVEVOAGENT_OUTPUT`` and
are never written back into the source tree or into ``COVEVOAGENT_DATA``.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "repo_root",
    "data_dir",
    "reference_spike_path",
    "models_dir",
    "output_dir",
    "cache_dir",
    "esm2_base_dir",
    "resolve_input",
    "resolve_output",
    "fresh_output_dir",
    "describe_environment",
]


def _env_path(name: str):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return Path(raw).expanduser().resolve()


def repo_root() -> Path:
    """Repository root.

    ``COVEVOAGENT_ROOT`` wins; otherwise it is inferred from this file's location
    (``<root>/src/covevoagent/paths.py``).
    """
    override = _env_path("COVEVOAGENT_ROOT")
    if override is not None:
        return override
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Input data root (read-only by convention)."""
    return _env_path("COVEVOAGENT_DATA") or (repo_root() / "data")


def reference_spike_path() -> Path:
    """Reference Spike FASTA supplied by the user (never redistributed here)."""
    override = _env_path("COVEVOAGENT_REFERENCE_SPIKE")
    return override or (data_dir() / "reference_spike.fasta")


def models_dir() -> Path:
    """Model root: base weights and trained adapters."""
    return _env_path("COVEVOAGENT_MODELS") or (repo_root() / "models")


def output_dir() -> Path:
    """Run-output root."""
    return _env_path("COVEVOAGENT_OUTPUT") or (repo_root() / "output")


def cache_dir() -> Path:
    """Scratch root. Everything here is safe to delete."""
    return _env_path("COVEVOAGENT_CACHE") or (repo_root() / ".cache")


def esm2_base_dir() -> Path:
    """Location of the ESM2-650M backbone.

    ``COVEVOAGENT_ESM2`` may point at a local directory or at a Hugging Face
    repository id; if unset we assume
    ``<COVEVOAGENT_MODELS>/esm2_t33_650M_UR50D``.
    """
    raw = os.environ.get("COVEVOAGENT_ESM2")
    if raw and raw.strip():
        # A bare Hugging Face repo id is returned as-is so transformers can fetch it.
        if not os.path.isabs(raw) and "/" in raw and not raw.startswith("."):
            return Path(raw)
        return Path(raw).expanduser().resolve()
    return models_dir() / "esm2_t33_650M_UR50D"


def resolve_input(path) -> Path:
    """Resolve a user-supplied input path against ``COVEVOAGENT_DATA``.

    Absolute paths, and relative paths that already exist relative to the
    working directory, are returned unchanged.
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (data_dir() / p).resolve()


def resolve_output(path) -> Path:
    """Resolve a user-supplied output path against ``COVEVOAGENT_OUTPUT``."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (output_dir() / p).resolve()


def fresh_output_dir(path, tag: str = "") -> Path:
    """Return an output directory that does not already contain files.

    The released scripts refuse to overwrite a previous run: if ``path`` exists
    and is non-empty we append a numeric suffix instead of writing into it.
    """
    base = resolve_output(path)
    candidate = base if not tag else base.parent / (base.name + "_" + tag)
    if not candidate.exists() or not any(candidate.iterdir()):
        return candidate
    idx = 1
    while True:
        alt = candidate.parent / (candidate.name + "_rerun%d" % idx)
        if not alt.exists() or not any(alt.iterdir()):
            return alt
        idx += 1


def describe_environment() -> dict:
    """Human-readable snapshot of the resolved configuration."""
    return {
        "COVEVOAGENT_ROOT": os.environ.get("COVEVOAGENT_ROOT", "(inferred)"),
        "repo_root": str(repo_root()),
        "data_dir": str(data_dir()),
        "models_dir": str(models_dir()),
        "output_dir": str(output_dir()),
        "cache_dir": str(cache_dir()),
        "esm2_base": str(esm2_base_dir()),
    }
