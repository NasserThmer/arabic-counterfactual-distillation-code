"""Create one output folder per run, with its config and environment recorded."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import paths

STAGES = ("smoke", "development", "final")   # smoke: any seed, never analysed
DEV_SEEDS = (42, 43, 44, 45, 46)
FINAL_SEEDS = (101, 102, 103, 104, 105)


def run_id(arm: str, budget: int, seed: int, when: datetime | None = None, lam: float | None = None) -> str:
    """YYYYMMDD-HHMM_<arm>_b<budget>_s<seed>[_l<lambda>]; lambda is added for pair-loss arms so
    that two lambdas started in the same minute get different folders."""
    when = when or datetime.now()
    rid = f"{when:%Y%m%d-%H%M}_{arm}_b{budget}_s{seed}"
    return rid if lam is None else f"{rid}_l{lam:.2f}"


def code_fingerprint() -> str:
    """Short SHA-256 over the code (acd/*.py) and the configs: recorded in every env.json, so a run
    can be traced to the exact code that produced it."""
    import hashlib
    h = hashlib.sha256()
    files = sorted(Path(__file__).parent.glob("*.py")) + sorted(paths.CONFIGS.rglob("*.yaml"))
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(),
                           "code": code_fingerprint()}
    for mod in ("torch", "transformers", "sklearn", "numpy"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            env[mod] = None
    try:
        import torch

        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return env


def new_run(stage: str, arm: str, budget: int, seed: int, config: dict[str, Any],
            root: Path | None = None) -> Path:
    """Make 04_outputs/<stage>/<run_id>/ and write config.json and env.json into it."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    seeds = {"development": DEV_SEEDS, "final": FINAL_SEEDS}.get(stage)
    if seeds is not None and seed not in seeds:
        raise ValueError(f"seed {seed} is not a {stage} seed {seeds}")
    if stage == "final" and not paths.FROZEN_PROTOCOL.exists():
        raise RuntimeError("Final runs need 01_protocol/frozen_protocol.json first")
    base = (root or paths.OUTPUTS) / stage
    lam = config.get("lambda")
    name = run_id(arm, budget, seed, lam=float(lam) if lam else None)
    out, k = base / name, 1
    while out.exists():          # same arm/budget/seed/lambda restarted within the minute
        k += 1
        out = base / f"{name}_r{k}"
    out.mkdir(parents=True)
    full = {"stage": stage, "arm": arm, "budget": budget, "seed": seed, **config}
    (out / "config.json").write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "env.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    return out
