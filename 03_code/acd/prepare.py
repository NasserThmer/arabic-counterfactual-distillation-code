"""Turn raw files into 02_data/processed/pairs.csv plus the manifest and audits of plan 3.1.

The raw column names of MA'AKS and of the dialect file are not fixed here on purpose: the
notebook 01_prepare_data shows the columns of each raw file and you fill one ColumnMap per file.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import data as D
from . import paths

LABELS = {"1": 1, "0": 0, "-1": 0, "pos": 1, "positive": 1, "neg": 0, "negative": 0,
          "ايجابي": 1, "إيجابي": 1, "سلبي": 0}


@dataclass
class ColumnMap:
    source_text: str
    target_text: str
    source_label: str
    target_label: str | None = None          # if missing: 1 - source_label
    pair_id: str | None = None               # if missing: <dataset>-<split>-<row>
    cluster_id: str | None = None            # if missing: same normalised source text = one cluster (hash)
    split: str | None = None                 # column holding the split, else pass split=
    split_map: dict = field(default_factory=dict)  # e.g. {"validation": "dev", "test": "test_msa"}
    extra: dict = field(default_factory=dict)  # e.g. {"edit_rule": "rule", "dialect": "dialect"}


def to_label(v) -> int:
    k = str(v).strip().lower()
    if k.endswith(".0"):
        k = k[:-2]
    if k not in LABELS:
        raise ValueError(f"unknown label value {v!r}; add it to prepare.LABELS")
    return LABELS[k]


def build_pairs(raw: pd.DataFrame, cmap: ColumnMap, dataset: str, split: str | None = None) -> pd.DataFrame:
    out = pd.DataFrame({
        "source_text": raw[cmap.source_text].astype(str).str.strip(),
        "target_text": raw[cmap.target_text].astype(str).str.strip(),
        "source_label": raw[cmap.source_label].map(to_label),
    })
    out["target_label"] = raw[cmap.target_label].map(to_label) if cmap.target_label else 1 - out.source_label
    out["split"] = raw[cmap.split].astype(str).str.strip().replace(cmap.split_map) if cmap.split else split
    if out["split"].isna().any() or not out["split"].isin(D.SPLITS).all():
        raise ValueError(f"split values must be {D.SPLITS} (use split= or ColumnMap.split_map); got {sorted(set(out.split.astype(str)))}")
    out["dataset"] = dataset
    if cmap.pair_id:
        out["pair_id"] = dataset + "-" + raw[cmap.pair_id].astype(str)
    else:
        out["pair_id"] = [f"{dataset}-{s}-{i:05d}" for i, s in zip(range(len(out)), out.split)]
    if cmap.cluster_id:
        out["cluster_id"] = dataset + "-" + raw[cmap.cluster_id].astype(str)
    else:
        # hash of the normalised source: stable across files, so the same sentence in two
        # splits lands in one cluster and validate_pairs reports the leak
        out["cluster_id"] = [f"{dataset}-g" + hashlib.sha1(D.normalise(t).encode("utf-8")).hexdigest()[:12]
                             for t in out.source_text]
    for new, col in cmap.extra.items():
        out[new] = raw[col].values
    return out[D.PAIR_COLUMNS + [c for c in out.columns if c not in D.PAIR_COLUMNS]]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_manifest(files, notes: dict | None = None) -> pd.DataFrame:
    """Source, size and SHA-256 of every raw file -> 02_data/manifests/raw_files.csv."""
    rows = [{"file": str(Path(f).relative_to(paths.ROOT)) if paths.ROOT in Path(f).parents else str(f),
             "bytes": Path(f).stat().st_size, "sha256": sha256(Path(f)), **(notes or {}).get(Path(f).name, {})}
            for f in files]
    df = pd.DataFrame(rows)
    paths.MANIFESTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.MANIFESTS / "raw_files.csv", index=False)
    return df


def data_manifest(pairs: pd.DataFrame, audit_status: str = "unaudited") -> pd.DataFrame:
    """Plan 3.1 step 6: source, split, pair_id, group_id, labels, edit_rule, dialect, audit_status."""
    m = pd.DataFrame({"source": pairs["dataset"], "split": pairs["split"], "pair_id": pairs["pair_id"],
                      "group_id": pairs["cluster_id"], "source_label": pairs["source_label"],
                      "target_label": pairs["target_label"],
                      "edit_rule": pairs.get("edit_rule", pd.Series(pd.NA, index=pairs.index)),
                      "dialect": pairs.get("dialect", pd.Series(pd.NA, index=pairs.index)),
                      "audit_status": audit_status})
    m.to_csv(paths.MANIFESTS / "data_manifest.csv", index=False)
    return m


def split_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    return pairs.groupby("split").agg(pairs=("pair_id", "size"), clusters=("cluster_id", "nunique"),
                                      positive_sources=("source_label", "sum")).reindex(D.SPLITS).dropna(how="all")


def review_sample(pairs: pd.DataFrame, split: str, n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Plan 3.1 step 4: stratified sample (polarity, and edit rule when present) for two reviewers."""
    p = pairs[pairs.split == split]
    by = ["source_label"] + (["edit_rule"] if "edit_rule" in p and p.edit_rule.notna().any() else [])
    frac = min(1.0, n / max(len(p), 1))
    s = pd.concat([g.sample(max(1, round(len(g) * frac)), random_state=seed) for _, g in p.groupby(by)]).head(n)
    cols = ["pair_id", "cluster_id", "source_text", "target_text", "source_label", "target_label"]
    sheet = s[cols].copy()
    for r in ("A", "B"):
        for item in ("labels_ok", "natural", "topic_kept", "polarity_flipped"):
            sheet[f"{r}_{item}"] = ""
    sheet["notes"] = ""
    return sheet


def save_processed(pairs: pd.DataFrame) -> Path:
    problems = D.validate_pairs(pairs)
    if problems:
        raise ValueError("not saved:\n- " + "\n- ".join(problems))
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    f = paths.PROCESSED / "pairs.csv"
    pairs.to_csv(f, index=False, encoding="utf-8")
    (paths.MANIFESTS / "pairs_sha256.json").write_text(json.dumps({"pairs.csv": sha256(f)}, indent=2))
    return f
