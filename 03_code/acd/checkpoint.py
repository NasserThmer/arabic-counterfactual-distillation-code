"""Mid-run checkpoints, so a Colab disconnect resumes a training run where it stopped.

A checkpoint holds everything the training loop needs to continue exactly: the trainable weights
(frozen embeddings are rebuilt from the pre-trained checkpoint), optimiser and scheduler state, the
step counter and log, the batch-order and partner random streams, and the Python / NumPy / torch
RNG states (dropout). It is written every `every_minutes` (base.yaml: runtime.checkpoint_minutes),
atomically (temporary file, then rename), and deleted when the run finishes.

Checkpoints are local to the independent working copy.
A checkpoint is used only if its fingerprint (arm, budget, seed, lambda, settings, training ids)
matches the run being started; otherwise it is ignored and replaced.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import paths


def ckpt_dir() -> Path:
    default = paths.ROOT / "09_pairwise_correction" / "checkpoints"
    target = Path(os.environ.get("ACD_CKPT_DIR", default)).resolve()
    if not target.is_relative_to(default.resolve()):
        raise ValueError("Checkpoint directory must be inside the working copy's checkpoint folder")
    return target


def fingerprint(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:20]


# ------------------------------------------------------------------ RNG
def rng_state() -> dict:
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ------------------------------------------------------------------ model state without frozen weights
def trainable_state(model) -> dict:
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k not in frozen}


def load_trainable_state(model, state: dict) -> None:
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - frozen:
        raise RuntimeError(f"checkpoint does not fit the model: missing {sorted(set(missing) - frozen)[:5]}, "
                           f"unexpected {unexpected[:5]}")


class Checkpointer:
    """One file per unit of work (a student run or a teacher)."""

    def __init__(self, name: str, fp: str, every_minutes: float = 5.0, directory: Path | None = None):
        self.path = Path(directory or ckpt_dir()) / f"{name}.pt"
        self.fp = fp
        self.every = float(every_minutes) * 60.0
        self.last = time.time()

    def load(self) -> dict | None:
        if not self.path.exists():
            return None
        try:
            obj = torch.load(self.path, map_location="cpu", weights_only=False)
        except Exception as e:                       # truncated by a disconnect during the write
            print(f"checkpoint {self.path.name} unreadable ({type(e).__name__}); starting this run again")
            return None
        if obj.get("fingerprint") != self.fp:
            print(f"checkpoint {self.path.name} belongs to other settings; ignored")
            return None
        return obj

    def due(self) -> bool:
        return self.every >= 0 and time.time() - self.last >= self.every

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        torch.save({"fingerprint": self.fp, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), **state}, tmp)
        os.replace(tmp, self.path)
        self.last = time.time()

    def clear(self) -> None:
        for p in (self.path, self.path.with_suffix(".tmp")):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
