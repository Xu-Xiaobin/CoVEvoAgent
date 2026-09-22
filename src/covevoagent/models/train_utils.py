import json
import logging
import os
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from covevoagent.config_loader import load_config


LOGGER = logging.getLogger(__name__)


def utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} is not a mapping.")
    return data


def save_json(obj: Dict[str, Any], path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def setup_logging(output_dir: str, log_name: str = "run.log", level: int = logging.INFO) -> str:
    ensure_dir(output_dir)
    log_path = os.path.join(output_dir, log_name)
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.INFO)
    LOGGER.info("Logging initialized. log_file=%s", log_path)
    return log_path


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        from transformers.trainer_utils import set_seed as hf_set_seed

        hf_set_seed(seed)
    except Exception:
        # Keep function usable in lightweight data-prep environments without transformers.
        pass


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def parse_kv_overrides(kvs: Optional[list[str]]) -> Dict[str, Any]:
    """
    Parse dotted key overrides like:
      training.max_steps=20
      distributed.use_deepspeed=false
    """
    if not kvs:
        return {}

    def parse_scalar(s: str) -> Any:
        lower = s.lower()
        if lower == "true":
            return True
        if lower == "false":
            return False
        if lower == "null" or lower == "none":
            return None
        try:
            if "." in s:
                return float(s)
            return int(s)
        except ValueError:
            return s

    out: Dict[str, Any] = {}
    for item in kvs:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected key=value.")
        key, value = item.split("=", 1)
        value_obj = parse_scalar(value)
        parts = key.split(".")
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = value_obj
    return out


@dataclass
class EarlyStopConfig:
    metric_name: str
    patience: int
    greater_is_better: bool


def get_nested(cfg: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur = cfg
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def require_keys(cfg: Dict[str, Any], keys: list[str]) -> None:
    missing = []
    for k in keys:
        if get_nested(cfg, k, default=None) is None:
            missing.append(k)
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")
