"""CoVEvoAgent -- a sequence-only engine for SARS-CoV-2 Spike evolution.

The package is organised in layers that mirror the analysis pipeline:

``covevoagent.models``
    Model definitions, the ESM2/LoRA loader, and metric helpers.
``covevoagent.training``
    LoRA masked-language-model domain adaptation (DAPT) and DMS supervised
    fine-tuning (multi-assay regression, CoVEvo and CoVEvo-escape), with their released configurations.
``covevoagent.evaluation``
    Independent evaluators, split-conformal calibration, leakage and prior audits.
``covevoagent.data_prep``
    The eight-step GISAID processing pipeline and the phylogeny steps.
``covevoagent.surveillance``
    Historical surveillance and scoring analyses; the deployable loop is not shipped.
``covevoagent.prospective``
    Pre-registered and post-freeze prospective experiments.
``covevoagent.benchmark``
    External baselines, ProteinGym and cross-antigen comparisons.
``covevoagent.serology``
    Antigenic cartography and serological distance controls.
``covevoagent.reporting``
    The auditable reporting layer and its evaluation harness.
``covevoagent.scheduler`` / ``covevoagent.verification``
    Cadence triggers, ingest-gate decisions and document-claim verification.

Paths are configuration-driven; see :mod:`covevoagent.paths`.
"""

from __future__ import annotations

from covevoagent import paths  # noqa: F401  (importable as `from covevoagent import paths`)

__version__ = "1.1.0"

__all__ = ["__version__", "paths"]
