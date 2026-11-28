"""Load base.yaml + an arm YAML into one plain dict."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from . import paths

ARMS = ("A", "B", "C", "D", "B_shuffle", "D_shuffle", "CSGD", "CSGD_shuffled", "CSGD_ce_both", "KD_norm_matched")


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(arm: str, overrides: dict[str, Any] | None = None, configs_dir: Path | None = None) -> dict:
    d = configs_dir or paths.CONFIGS
    base = yaml.safe_load((d / "base.yaml").read_text(encoding="utf-8"))
    arm_file = d / "arms" / f"{arm.lower()}.yaml"
    if not arm_file.exists():
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    cfg = _merge(base, yaml.safe_load(arm_file.read_text(encoding="utf-8")))
    return _merge(cfg, overrides or {})
