"""CoVEvoAgent -- a sequence-only engine for SARS-CoV-2 Spike evolution.

The package is organised in layers that mirror the analysis pipeline:

``covevoagent.models``
    Model definitions, the ESM2/LoRA loader, and metric helpers.
``covevoagent.training``
    LoRA masked-language-model domain adaptation (DAPT) and DMS supervised
    fine-tuning (v2 / v3 / v4-escape), with their released configurations.
``covevoagent.evaluation``
    Independent evaluators, split-conformal calibration, leakage and prior audits.
``covevoagent.data_prep``
    The eight-step GISAID processing pipeline and the phylogeny steps.
``covevoagent.surveillance``
    The deployable loop: ingest a batch, score it, rank risk, replay it.
``covevoagent.prospective``
    Pre-registered and post-freeze prospective experiments.
``covevoagent.benchmark``
    External baselines, ProteinGym and cross-antigen comparisons.
``covevoagent.serology``
    Antigenic cartography and serological distance controls.
``covevoagent.reporting``
    The auditable reporting layer and its evaluation harness.
``covevoagent.scheduler`` / ``covevoagent.orchestration`` / ``covevoagent.verification``
    Cadence triggers, ingest-gate decisions and document-claim verification.

Paths are configuration-driven; see :mod:`covevoagent.paths`.
"""

from __future__ import annotations

from covevoagent import paths  # noqa: F401  (importable as `from covevoagent import paths`)

__version__ = "1.0.0"

__all__ = ["__version__", "paths"]
