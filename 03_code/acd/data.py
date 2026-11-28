"""Pair data: validation, overlap audit, nested label budgets, batches and shuffled partners.

Processed pair file (02_data/processed/pairs.csv), one row per counterfactual pair:
    pair_id, cluster_id, split, source_text, target_text, source_label, target_label,
    edit_rule (optional), dialect (optional), dataset
split is one of: train, dev, test_msa, test_dialect.
Labels: 1 = positive, 0 = negative. target_label must equal 1 - source_label.

A single-text test set (e.g. MDS-3, no pairs) goes in 02_data/processed/singles_<name>.csv with
    text_id, cluster_id, text, label, dialect (optional)
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths

PAIR_COLUMNS = ["pair_id", "cluster_id", "split", "source_text", "target_text", "source_label", "target_label"]
SPLITS = ("train", "dev", "test_msa", "test_dialect")
TEST_SPLITS = ("test_msa", "test_dialect")

_TATWEEL = "ـ"
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_SPACES = re.compile(r"\s+")


# ------------------------------------------------------------------ normalisation / audit
def normalise(text: str) -> str:
    """Matching key only (plan 3.1 step 2): NFKC, no tatweel, no diacritics, single spaces.
    Training always uses the original text."""
    t = unicodedata.normalize("NFKC", str(text))
    t = t.replace(_TATWEEL, "")
    t = _DIACRITICS.sub("", t)
    return _SPACES.sub(" ", t).strip()


def validate_pairs(df: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    problems = []
    missing = [c for c in PAIR_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    if df["pair_id"].duplicated().any():
        problems.append(f"duplicated pair_id: {df.loc[df.pair_id.duplicated(), 'pair_id'].tolist()[:5]}")
    bad_split = sorted(set(df["split"]) - set(SPLITS))
    if bad_split:
        problems.append(f"unknown split values: {bad_split}")
    for c in ("source_label", "target_label"):
        if not df[c].isin([0, 1]).all():
            problems.append(f"{c} must be 0/1")
    if (df["source_label"] + df["target_label"] != 1).any():
        n = int((df["source_label"] + df["target_label"] != 1).sum())
        problems.append(f"{n} pairs whose labels are not opposite")
    for c in ("source_text", "target_text"):
        empty = df[c].isna() | (df[c].astype(str).str.strip() == "")
        if empty.any():
            problems.append(f"{int(empty.sum())} empty {c}")
    same = df["source_text"].map(normalise) == df["target_text"].map(normalise)
    if same.any():
        problems.append(f"{int(same.sum())} pairs whose two sides are identical after normalisation")
    # a cluster must not cross splits
    cross = df.groupby("cluster_id")["split"].nunique()
    if (cross > 1).any():
        problems.append(f"{int((cross > 1).sum())} clusters appear in more than one split")
    return problems


def overlap_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Exact normalised-text matches between splits (both sides of every pair).
    Returns one row per (split_a, split_b) with the count and example pair ids."""
    rows = []
    long = pd.concat([
        df[["pair_id", "split", "source_text"]].rename(columns={"source_text": "text"}).assign(side="source"),
        df[["pair_id", "split", "target_text"]].rename(columns={"target_text": "text"}).assign(side="target"),
    ])
    long["key"] = long["text"].map(normalise)
    splits = [s for s in SPLITS if s in set(df["split"])]
    for i, a in enumerate(splits):
        for b in splits[i:]:
            ka = long[long.split == a]
            kb = long[long.split == b]
            if a == b:
                dup = ka[ka.duplicated("key", keep=False) & ~ka.duplicated(["key", "pair_id"], keep=False)]
                ids = sorted(set(dup.pair_id))
            else:
                common = set(ka.key) & set(kb.key)
                ids = sorted(set(ka[ka.key.isin(common)].pair_id) | set(kb[kb.key.isin(common)].pair_id))
            rows.append({"split_a": a, "split_b": b, "n_pairs_involved": len(ids),
                         "example_pair_ids": ";".join(map(str, ids[:10]))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ loading
def load_pairs(path: Path | None = None) -> pd.DataFrame:
    path = path or (paths.PROCESSED / "pairs.csv")
    df = pd.read_csv(path, dtype={"pair_id": str, "cluster_id": str})
    problems = validate_pairs(df)
    if problems:
        raise ValueError("pairs.csv failed validation:\n- " + "\n- ".join(problems))
    return df


def load_singles(name: str) -> pd.DataFrame:
    df = pd.read_csv(paths.PROCESSED / f"singles_{name}.csv", dtype={"text_id": str, "cluster_id": str})
    if not df["label"].isin([0, 1]).all():
        raise ValueError("singles labels must be 0/1 (filter MDS-3 to positive/negative first)")
    return df


# ------------------------------------------------------------------ nested budgets
def legacy_sample(train: pd.DataFrame, n: int = 384, seed: int = 42) -> list[str]:
    """The training sample of the development notebook CSGD_Factorial_Comparison_Colab
    (sklearn stratified split on source_label, random_state 42, rows in file order).
    Identical to the earlier run only if `train` has the same rows in the same order."""
    from sklearn.model_selection import train_test_split
    if n >= len(train):                       # as in the old notebook's sample_pairs
        return train["pair_id"].astype(str).tolist()
    sel, _ = train_test_split(train, train_size=n, random_state=seed, stratify=train["source_label"])
    return sel.sort_index()["pair_id"].astype(str).tolist()


def make_budgets(train: pd.DataFrame, sizes=(384, 899), data_seed: int = 42,
                 first_ids: list[str] | None = None) -> dict[int, list[str]]:
    """Nested, polarity-stratified budgets that keep whole clusters together.
    Clusters are ordered once (stratified by the source polarity of their first pair) and each
    budget takes the shortest prefix reaching its size, so 384 is contained in 899 and in 'full'.
    first_ids (e.g. legacy_sample) puts the clusters of those pairs at the front of the order,
    so the smallest budget reproduces an earlier sample and the larger ones still contain it."""
    rng = np.random.default_rng(data_seed)
    clusters = train.groupby("cluster_id").agg(n=("pair_id", "size"), y=("source_label", "first"))
    order_by_class = {}
    for y, grp in clusters.groupby("y"):
        ids = grp.index.to_numpy().copy()
        rng.shuffle(ids)
        order_by_class[y] = list(ids)
    # interleave the two classes in proportion to their share
    share1 = clusters.loc[clusters.y == 1, "n"].sum() / clusters["n"].sum()
    order, taken = [], {0: 0, 1: 0}
    got = {0: 0, 1: 0}
    while taken[0] < len(order_by_class.get(0, [])) or taken[1] < len(order_by_class.get(1, [])):
        tot = got[0] + got[1]
        want1 = (got[1] < share1 * (tot + 1)) and taken[1] < len(order_by_class.get(1, []))
        y = 1 if want1 or taken[0] >= len(order_by_class.get(0, [])) else 0
        c = order_by_class[y][taken[y]]
        taken[y] += 1
        got[y] += int(clusters.loc[c, "n"])
        order.append(c)
    front = []
    if first_ids:
        cid = train.set_index(train["pair_id"].astype(str))["cluster_id"]
        front = list(dict.fromkeys(cid[list(first_ids)]))
        order = front + [c for c in order if c not in set(front)]
    cum = clusters.loc[order, "n"].cumsum().to_numpy()
    by_cluster = train.groupby("cluster_id")["pair_id"].apply(list)
    budgets = {}
    for s in sizes:
        k = max(int(np.searchsorted(cum, s) + 1), len(front))   # never cut the legacy sample
        budgets[s] = [pid for c in order[:k] for pid in sorted(by_cluster[c])]
    budgets[len(train)] = [pid for c in order for pid in sorted(by_cluster[c])]
    return budgets


def save_budgets(budgets: dict[int, list[str]], out_dir: Path | None = None) -> None:
    out_dir = out_dir or paths.PROCESSED
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, ids in budgets.items():
        (out_dir / f"budget_{n}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")


def load_budget(n: int, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows of the training split in budget n. n may be the nominal size (384, 899) or 'full'."""
    df = df if df is not None else load_pairs()
    train = df[df.split == "train"]
    if n in ("full", None) or n == len(train):
        f = paths.PROCESSED / f"budget_{len(train)}.txt"
    else:
        f = paths.PROCESSED / f"budget_{n}.txt"
    ids = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    sub = train.set_index("pair_id").loc[ids].reset_index()
    return sub


# ------------------------------------------------------------------ batches
def make_batches(labels: np.ndarray, batch_pairs: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shared batch order for every arm within a seed (depends only on labels, size and rng).
    Polarity-stratified; afterwards every batch holds 0 or >= 2 pairs of each source polarity
    (a lone pair is moved to the smallest other batch that already has its class), so the
    shuffled-partner control can always find a derangement. Batches may then exceed batch_pairs by a few."""
    labels = np.asarray(labels)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    n = len(labels)
    nb = max(1, int(np.ceil(n / batch_pairs)))
    cut_p = np.round(np.linspace(0, len(pos), nb + 1)).astype(int)
    cut_n = np.round(np.linspace(0, len(neg), nb + 1)).astype(int)
    batches = [list(pos[cut_p[j]:cut_p[j + 1]]) + list(neg[cut_n[j]:cut_n[j + 1]]) for j in range(nb)]
    for y in (0, 1):
        while True:
            counts = [int((labels[b] == y).sum()) for b in batches]
            lone = [j for j, c in enumerate(counts) if c == 1]
            if not lone:
                break
            j = lone[0]
            hosts = [h for h, c in enumerate(counts) if c >= 1 and h != j]
            if not hosts:              # the class has a single pair in the whole set
                break
            h = min(hosts, key=lambda h: len(batches[h]))
            item = next(i for i in batches[j] if labels[i] == y)
            batches[j].remove(item)
            batches[h].append(item)
    out = []
    for b in batches:
        if b:
            b = np.array(b, dtype=int)
            rng.shuffle(b)
            out.append(b)
    return out


def shuffled_partners(labels: np.ndarray, clusters: np.ndarray, rng: np.random.Generator,
                      tries: int = 200) -> np.ndarray:
    """Permutation p of batch positions such that, for every i: p[i] != i, labels[p[i]] == labels[i]
    and clusters[p[i]] != clusters[i]. The pair loss then compares source i with target p[i]."""
    n = len(labels)
    perm = np.arange(n)
    for y in np.unique(labels):
        idx = np.flatnonzero(labels == y)
        if len(idx) < 2:
            raise ValueError("a polarity class has a single pair in this batch")
        for _ in range(tries):
            p = rng.permutation(idx)
            if np.all(p != idx) and np.all(clusters[p] != clusters[idx]):
                perm[idx] = p
                break
        else:
            raise ValueError("no valid shuffled partners for this batch (clusters too concentrated)")
    return perm


@dataclass
class EncodedPairs:
    pair_ids: list[str]
    cluster_ids: np.ndarray
    labels: np.ndarray          # source labels, shape (N,)
    src: dict                   # tokenizer outputs for source texts (tensors, N x L)
    tgt: dict                   # tokenizer outputs for target texts


def encode_pairs(df: pd.DataFrame, tokenizer, max_length: int) -> tuple[EncodedPairs, dict]:
    """Tokenise both sides once. Returns the encoding and a truncation report (plan 4.1)."""
    kw = dict(truncation=True, max_length=max_length, padding="max_length", return_tensors="pt")
    src = tokenizer(df["source_text"].astype(str).tolist(), **kw)
    tgt = tokenizer(df["target_text"].astype(str).tolist(), **kw)
    full_src = tokenizer(df["source_text"].astype(str).tolist(), truncation=False)["input_ids"]
    full_tgt = tokenizer(df["target_text"].astype(str).tolist(), truncation=False)["input_ids"]
    trunc = np.array([len(a) > max_length or len(b) > max_length for a, b in zip(full_src, full_tgt)])
    same = (src["input_ids"] == tgt["input_ids"]).all(dim=1).numpy()
    report = {"n_pairs": len(df), "truncated_pairs": int(trunc.sum()),
              "identical_after_tokenisation": int(same.sum()),
              "identical_pair_ids": df["pair_id"][same].tolist()}
    enc = EncodedPairs(df["pair_id"].astype(str).tolist(), df["cluster_id"].astype(str).to_numpy(),
                       df["source_label"].to_numpy().astype(int), dict(src), dict(tgt))
    return enc, report
