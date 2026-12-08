import logging
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
from transformers import AutoModelForMaskedLM, AutoTokenizer


LOGGER = logging.getLogger(__name__)


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.mask_token_id is None:
        raise ValueError(
            f"Tokenizer for {model_name_or_path} has no mask token. "
            "MLM training requires mask token."
        )
    if tokenizer.pad_token_id is None:
        # ESM tokenizer normally has pad; fallback for safety.
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_mlm_model(model_name_or_path: str):
    model = AutoModelForMaskedLM.from_pretrained(model_name_or_path)
    return model


def list_linear_module_names(model: nn.Module) -> List[str]:
    names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            names.append(name)
    return names


def list_attention_related_module_names(model: nn.Module) -> List[str]:
    out = []
    for name, _module in model.named_modules():
        lower = name.lower()
        if any(k in lower for k in ["attention", "query", "key", "value", "dense"]):
            out.append(name)
    return out


def infer_present_suffixes(module_names: Sequence[str], suffix_candidates: Sequence[str]) -> List[str]:
    present = []
    for suffix in suffix_candidates:
        if any(name.endswith(suffix) for name in module_names):
            present.append(suffix)
    return present


def get_trainable_ratio(model: nn.Module) -> Dict[str, float]:
    total = 0
    trainable = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    ratio = trainable / total if total > 0 else 0.0
    return {
        "trainable_params": float(trainable),
        "total_params": float(total),
        "trainable_ratio": ratio,
    }


def apply_lora(
    model: nn.Module,
    lora_cfg: Dict,
    fallback_target_modules: Sequence[str] | None = None,
):
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError("peft is required for LoRA. Please install peft.") from exc

    linear_names = list_linear_module_names(model)

    requested_targets = lora_cfg.get("target_modules", ["query", "key", "value", "dense"])
    present_targets = infer_present_suffixes(linear_names, requested_targets)
    if not present_targets and fallback_target_modules:
        present_targets = infer_present_suffixes(linear_names, fallback_target_modules)

    if not present_targets:
        raise ValueError(
            "No target modules matched LoRA targets. "
            f"requested={requested_targets}, fallback={fallback_target_modules}"
        )

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 8)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=present_targets,
    )
    model = get_peft_model(model, peft_config)

    train_lm_head = bool(lora_cfg.get("train_lm_head", False))
    if train_lm_head:
        for name, param in model.named_parameters():
            if "lm_head" in name:
                param.requires_grad = True

    ratio = get_trainable_ratio(model)
    LOGGER.info(
        "LoRA injected. target_modules=%s trainable=%s total=%s ratio=%.6f",
        present_targets,
        int(ratio["trainable_params"]),
        int(ratio["total_params"]),
        ratio["trainable_ratio"],
    )

    return model, present_targets, ratio


def maybe_load_adapter(model, adapter_path: str | None, is_trainable: bool = False):
    if not adapter_path:
        return model
    try:
        from peft import PeftModel
    except ImportError as exc:
        raise ImportError("peft is required to load adapters.") from exc
    LOGGER.info("Loading adapter from %s", adapter_path)
    return PeftModel.from_pretrained(model, adapter_path, is_trainable=is_trainable)


def save_adapter(model, output_dir: str) -> None:
    # PeftModel.save_pretrained stores adapter weights only.
    model.save_pretrained(output_dir)


def merge_and_save_adapter(model, output_dir: str) -> None:
    if not hasattr(model, "merge_and_unload"):
        raise ValueError("Model is not a PEFT model or does not support merge_and_unload.")
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir)


def tokenizer_special_tokens_summary(tokenizer) -> Dict[str, Tuple[str, int]]:
    return {
        "mask": (str(tokenizer.mask_token), int(tokenizer.mask_token_id)),
        "pad": (str(tokenizer.pad_token), int(tokenizer.pad_token_id)),
        "cls": (str(tokenizer.cls_token), int(tokenizer.cls_token_id)),
        "eos": (str(tokenizer.eos_token), int(tokenizer.eos_token_id)),
    }


# Directory names a released checkpoint may use for its LoRA adapter. Training
# runs wrote `best_adapter`; the released bundles use `adapter`. Both are plain
# PEFT adapter directories and resolve the same model.
ADAPTER_DIR_CANDIDATES = ("best_adapter", "adapter", "final_adapter")


def resolve_adapter_dir(model_dir):
    """Return the adapter directory inside ``model_dir``.

    Accepts a directory that either *is* an adapter or *contains* one under any of
    :data:`ADAPTER_DIR_CANDIDATES`. Raises ``FileNotFoundError`` naming the paths
    it looked at, so a wrong layout fails loudly instead of silently scoring from
    the base model.
    """
    root = Path(model_dir)
    if (root / "adapter_config.json").exists():
        return root
    for name in ADAPTER_DIR_CANDIDATES:
        candidate = root / name
        if (candidate / "adapter_config.json").exists():
            return candidate
    looked = [str(root)] + [str(root / n) for n in ADAPTER_DIR_CANDIDATES]
    raise FileNotFoundError(
        "No PEFT adapter_config.json found for model_dir=%s. Looked in: %s"
        % (root, ", ".join(looked))
    )


# The two supervised head bundles use DIFFERENT filenames, and the distinction is
# load-bearing: the CoVEvo heads expect a 10300/10302-wide fused feature vector, the
# CoVEvo-escape heads expect 14142, so loading the wrong one fails on a tensor-size
# mismatch (or, worse, would load if the widths ever coincided). Each consumer therefore
# names the head it needs rather than letting a search pick one.
#
# The CoVEvo-escape trainer originally wrote its head under the CoVEvo name -- a
# copy-paste of the CoVEvo trainer's output line, visible in `train_covevo_escape.py` --
# so the escape loader also accepts that name, but only when no escape-named file is present.
HEAD_COVEVO = "covevo_head.pt"
HEAD_COVEVO_ESCAPE = "covevo_escape_head.pt"
HEAD_BUNDLE_CANDIDATES = (HEAD_COVEVO_ESCAPE, HEAD_COVEVO, "head.pt")

# Where the separately distributed head bundles live. The two heads are 60.4 MB and
# 107.9 MB; the larger one is over GitHub's 100 MB per-file limit, so neither is
# committed. Both travel in one Zenodo deposit with the other large files; users
# download them (link in README.md) and point this variable at the directory holding
# them.
HEADS_DIR_ENV = "COVEVOAGENT_HEADS"


def resolve_head_path(model_dir, head_name=None, heads_dir=None):
    """Return the supervised head bundle for ``model_dir``.

    ``head_name`` should be given whenever the caller knows which model it is loading
    (:data:`HEAD_COVEVO` or :data:`HEAD_COVEVO_ESCAPE`), because the two bundles are **not**
    interchangeable: their fused feature vectors differ in width (10302 vs 14142), so
    an unqualified search can return the wrong one. Passing it restricts the search to
    that filename. ``None`` -- for callers that genuinely accept either -- searches all
    of :data:`HEAD_BUNDLE_CANDIDATES`.

    Two locations are tried, in this order:

    1. ``model_dir`` itself, as the training runs wrote it;
    2. **an external heads directory**, because neither head is shipped in the
       repository. That directory comes from the ``heads_dir`` argument, else from the
       environment variable :data:`HEADS_DIR_ENV`.

    Raises ``FileNotFoundError`` naming every path it looked at, so a wrong layout fails
    loudly instead of silently scoring from an untrained head.
    """
    names = (head_name,) if head_name else HEAD_BUNDLE_CANDIDATES
    root = Path(model_dir)
    if root.suffix == ".pt" and root.is_file():
        return root

    looked = []
    for name in names:
        candidate = root / name
        looked.append(str(candidate))
        if candidate.is_file():
            return candidate

    ext = heads_dir or os.environ.get(HEADS_DIR_ENV)
    if ext:
        ext_root = Path(ext)
        for name in names:
            candidate = ext_root / name
            looked.append(str(candidate))
            if candidate.is_file():
                return candidate

    wanted = head_name or "covevo_head.pt or covevo_escape_head.pt"
    raise FileNotFoundError(
        "No head bundle (%s) found. Looked in: %s. The head bundles are NOT shipped in "
        "the repository -- they are 60.4 MB and 107.9 MB and the larger one exceeds "
        "GitHub's 100 MB file limit, so both are deposited externally. Download them as "
        "described in README.md ('Large files to download') and set %s to the "
        "directory that holds them."
        % (wanted, ", ".join(looked), HEADS_DIR_ENV)
    )

