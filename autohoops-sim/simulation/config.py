"""Reads and writes the YAML settings. Relative paths start at the simulator folder."""
from __future__ import annotations

import copy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


def resolve(path) -> Path:
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p


def load_yaml(path_or_dict) -> dict:
    """Load a YAML file. A dict is accepted too and is copied."""
    if path_or_dict is None:
        return {}
    if isinstance(path_or_dict, dict):
        return copy.deepcopy(path_or_dict)
    with open(resolve(path_or_dict)) as f:
        return yaml.safe_load(f) or {}


def deep_update(base: dict, override: dict | None) -> dict:
    """Copy the settings in override over those in base, keeping anything override leaves out. Changes base."""
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def save_yaml(data: dict, path):
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(_plain(data), f, sort_keys=False)


def _plain(x):
    import numpy as np
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x
