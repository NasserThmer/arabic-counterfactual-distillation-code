"""Project paths that work the same on the PC and in Colab (Google Drive).

The project root is found in this order:
1. the ACD_ROOT environment variable;
2. the nearest parent folder of this file that contains 01_protocol/ and 03_code/;
3. Google Drive in Colab: MyDrive/<name>, MyDrive/Research/<name>, or a folder backed up
   from the PC by Google Drive for desktop, which Colab shows under
   /content/drive/Othercomputers/<computer>/.../<name>.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_NAME = "arabic-counterfactual-distillation-code"
_MARKERS = ("01_protocol", "03_code")
_DRIVE = Path("/content/drive")


def drive_candidates() -> list[Path]:
    """Where the synced project folder can appear in Colab, most likely first."""
    c = [_DRIVE / "MyDrive" / PROJECT_NAME, _DRIVE / "MyDrive" / "Research" / PROJECT_NAME]
    other = _DRIVE / "Othercomputers"
    if other.is_dir():
        for pattern in (f"*/{PROJECT_NAME}", f"*/*/{PROJECT_NAME}", f"*/*/*/{PROJECT_NAME}"):
            c += sorted(other.glob(pattern))
    return c


def _is_root(p: Path) -> bool:
    return (p / "09_pairwise_correction/protocol/study2.json").is_file() and all((p / m).is_dir() for m in _MARKERS)


def find_root() -> Path:
    env = os.environ.get("ACD_ROOT")
    if env:
        p = Path(env).expanduser()
        if not _is_root(p):
            raise FileNotFoundError(f"ACD_ROOT={p} does not contain {_MARKERS}")
        return p
    for p in Path(__file__).resolve().parents:
        if _is_root(p):
            return p
    for p in drive_candidates():
        if _is_root(p):
            return p
    raise FileNotFoundError("Project root not found. Set ACD_ROOT to the project folder.")


ROOT = find_root()
PROTOCOL = ROOT / "01_protocol"
DATA = ROOT / "02_data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"
AUDITS = DATA / "audits"
CODE = ROOT / "03_code"
CONFIGS = CODE / "configs"
OUTPUTS = ROOT / "04_outputs"
DEV_RUNS = OUTPUTS / "development"
FINAL_RUNS = OUTPUTS / "final"
CACHE = OUTPUTS / "cache"
ANALYSIS = ROOT / "05_analysis"
FIGURES = ROOT / "06_figures"
PUB_FIGURES = FIGURES / "publication"
MANUSCRIPT = ROOT / "07_manuscript"
FROZEN_PROTOCOL = PROTOCOL / "frozen_protocol.json"
