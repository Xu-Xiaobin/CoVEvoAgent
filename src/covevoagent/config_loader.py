"""Config loading with machine-independent path resolution.

The released configurations are plain YAML. Paths inside them are written with
``${VAR}`` placeholders rather than absolute paths, and are expanded here at load
time:

===========================  ==================================================
placeholder                  expands to
===========================  ==================================================
``${ROOT}``                  :func:`covevoagent.paths.repo_root`
``${DATA}``                  :func:`covevoagent.paths.data_dir`
``${MODELS}``                :func:`covevoagent.paths.models_dir`
``${OUT}``                   :func:`covevoagent.paths.output_dir`
``${CACHE}``                 :func:`covevoagent.paths.cache_dir`
``${ESM2}``                  :func:`covevoagent.paths.esm2_base_dir`
===========================  ==================================================

Expansion is recursive, so a placeholder may appear anywhere in the tree, and
``~`` is expanded too. Because the placeholder layer only rewrites *paths*, the
scientific content of a configuration -- model hyper-parameters, feature lists,
split columns, thresholds -- is untouched: changing a placeholder changes where a
file is read from, never what is computed.

Every training and evaluation entry point calls :func:`load_config` rather than
reading YAML directly, so a configuration written for the authors' cluster still
loads after :func:`rewrite_legacy_paths` has been applied.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml

from covevoagent import paths

__all__ = [
    "PLACEHOLDERS",
    "expand_placeholders",
    "resolve_paths_in_obj",
    "load_config",
    "load_yaml",
    "find_legacy_paths",
    "rewrite_legacy_paths",
]

PLACEHOLDER_RE = re.compile(r"\$\{([A-Z_0-9]+)\}")

#: Path prefixes used by the authors' cluster. A released config contains none.
_LEGACY_MARKERS = ("/mnt/aoss/", "/mnt/afs/", "/home/", "/Users/", "/scratch/")

#: Prefixes that :func:`rewrite_legacy_paths` knows how to re-root.
_LEGACY_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("output/", "OUT"),
    ("models/", "MODELS"),
    ("data/", "DATA"),
)

_ENV_FUNCS = {
    "ROOT": "repo_root",
    "DATA": "data_dir",
    "MODELS": "models_dir",
    "OUT": "output_dir",
    "CACHE": "cache_dir",
    "ESM2": "esm2_base_dir",
}

PLACEHOLDERS = tuple(_ENV_FUNCS)


def _placeholder_map() -> Dict[str, str]:
    """Resolved value of every placeholder, as a string."""
    return {key: str(getattr(paths, fn)()) for key, fn in _ENV_FUNCS.items()}


def expand_placeholders(text: str) -> str:
    """Expand ``${VAR}`` placeholders and ``~`` in a single string."""
    mapping = _placeholder_map()

    def _sub(match):
        key = match.group(1)
        if key not in mapping:
            raise KeyError(
                "Unknown placeholder ${%s}. Known placeholders: %s"
                % (key, sorted(mapping))
            )
        return mapping[key]

    return os.path.expanduser(PLACEHOLDER_RE.sub(_sub, text))


def resolve_paths_in_obj(obj: Any, _key=None) -> Any:
    """Recursively expand placeholders in every string of a config tree."""
    if isinstance(obj, dict):
        return {k: resolve_paths_in_obj(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_paths_in_obj(v, _key) for v in obj]
    if isinstance(obj, str):
        return expand_placeholders(obj)
    return obj


def load_yaml(path) -> Dict[str, Any]:
    """Read a YAML file into a dict, without placeholder expansion."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError("Config at %s is not a mapping." % path)
    return data


def load_config(path, overrides: "Iterable[str] | None" = None) -> Dict[str, Any]:
    """Load a YAML config, expand placeholders, then apply ``key=value`` overrides."""
    from covevoagent.models.train_utils import deep_update, parse_kv_overrides

    cfg = resolve_paths_in_obj(load_yaml(path))
    if overrides:
        deep_update(cfg, parse_kv_overrides(list(overrides)))
    return cfg


def _is_legacy_path(value: str) -> bool:
    """True for an absolute path that lies outside this installation."""
    if not value.startswith("/") or "${" in value:
        return False
    roots = [str(paths.repo_root()), str(paths.data_dir()), str(paths.models_dir()),
             str(paths.output_dir()), str(paths.cache_dir())]
    if any(value.startswith(r) for r in roots):
        return False
    if any(marker in value for marker in _LEGACY_MARKERS):
        return True
    # Any other absolute path outside our own trees is also suspicious.
    return True


def find_legacy_paths(cfg: Any, _prefix: str = "") -> List[Tuple[str, str]]:
    """Return ``(config_key_path, value)`` for every absolute legacy path.

    An empty list is the expected state for the released configurations.
    """
    found: List[Tuple[str, str]] = []
    if isinstance(cfg, dict):
        for key, val in cfg.items():
            child = "%s.%s" % (_prefix, key) if _prefix else str(key)
            found += find_legacy_paths(val, child)
    elif isinstance(cfg, list):
        for idx, val in enumerate(cfg):
            found += find_legacy_paths(val, "%s[%d]" % (_prefix, idx))
    elif isinstance(cfg, str) and _is_legacy_path(cfg):
        found.append((_prefix, cfg))
    return found


def rewrite_legacy_paths(cfg: Any) -> Any:
    """Best-effort rewrite of absolute legacy paths onto environment directories.

    Only the known layouts are rewritten: a path whose tail begins with
    ``output/``, ``models/`` or ``data/`` is re-rooted at the matching
    environment directory. Anything else is left untouched and is reported by
    :func:`find_legacy_paths`.
    """
    if isinstance(cfg, dict):
        return {k: rewrite_legacy_paths(v) for k, v in cfg.items()}
    if isinstance(cfg, list):
        return [rewrite_legacy_paths(v) for v in cfg]
    if isinstance(cfg, str) and cfg.startswith("/"):
        for marker, env_key in _LEGACY_PREFIXES:
            idx = cfg.find("/" + marker)
            if idx != -1:
                tail = cfg[idx + 1 + len(marker):]
                base = _placeholder_map()[env_key]
                return str(Path(base) / tail) if tail else base
    return cfg
