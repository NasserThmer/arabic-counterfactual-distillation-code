"""Test fixtures: a throw-away project root (ACD_ROOT) with synthetic pairs and a tiny random BERT.

ACD_ROOT must be set before `acd` is imported, because acd.paths resolves the root at import time.
Nothing here downloads anything; the whole suite runs on CPU in about a minute.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1]
ROOT = Path(tempfile.mkdtemp(prefix="acd_test_root_"))
for d in ("01_protocol", "02_data/processed", "04_outputs", "05_analysis", "07_manuscript"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
shutil.copytree(CODE / "configs", ROOT / "03_code" / "configs")
os.environ["ACD_ROOT"] = str(ROOT)
os.environ["ACD_ALLOW_CPU"] = "1"                       # run_grid refuses CPU otherwise
os.environ["ACD_CKPT_DIR"] = str(ROOT / "checkpoints")
sys.path.insert(0, str(CODE))

POS = ["ممتاز", "رائع", "جميل", "احب", "افضل", "سعيد"]
NEG = ["سيء", "رديء", "اكره", "حزين", "اسوأ", "ممل"]
FILL = ["الفيلم", "المطعم", "الخدمة", "الكتاب", "المكان", "اليوم", "كان", "جدا", "هذا", "و"]


def _sentence(rng, words):
    return " ".join(list(rng.choice(FILL, 3)) + [rng.choice(words)] + list(rng.choice(FILL, 2)))


def synthetic_pairs(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, cid = [], 0
    for split, n_clusters in (("train", 30), ("dev", 10), ("test_msa", 8), ("test_dialect", 8)):
        for _ in range(n_clusters):
            cid += 1
            for k in range(int(rng.integers(1, 3))):          # 1-2 pairs per cluster
                y = int(rng.integers(0, 2))
                ctx = list(rng.choice(FILL, 3))
                a, b = (rng.choice(POS), rng.choice(NEG)) if y == 1 else (rng.choice(NEG), rng.choice(POS))
                rows.append({"pair_id": f"p{len(rows):04d}", "cluster_id": f"c{cid:03d}", "split": split,
                             "source_text": " ".join(ctx + [a]), "target_text": " ".join(ctx + [b]),
                             "source_label": y, "target_label": 1 - y, "dataset": "synthetic"})
    return pd.DataFrame(rows)


def _tiny_model_dir() -> Path:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    out = ROOT / "tiny_bert"
    if (out / "config.json").exists():
        return out
    out.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + POS + NEG + FILL
    (out / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    # transformers 4.x needs vocab_file=; 5.x ignores it and needs vocab={...}
    try:
        tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=False, strip_accents=False)
    except TypeError:
        tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=False, strip_accents=False)
    if tok.unk_token_id in tok(POS[0])["input_ids"]:
        tok = BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=False, strip_accents=False)
    assert tok.unk_token_id not in tok(POS[0])["input_ids"], "toy tokenizer maps Arabic to [UNK]"
    tok.save_pretrained(out)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=64, num_labels=2)
    import torch
    torch.manual_seed(0)
    BertForSequenceClassification(cfg).save_pretrained(out)
    return out


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def tiny_overrides():
    return {"model": {"name": str(_tiny_model_dir()), "revision": None, "max_length": 16},
            "optim": {"epochs": 1, "lr_student": 1e-3, "lr_teacher": 1e-3}}


@pytest.fixture(scope="session")
def pairs_csv(root):
    from acd import data as D
    df = synthetic_pairs()
    df.to_csv(root / "02_data" / "processed" / "pairs.csv", index=False)
    D.save_budgets(D.make_budgets(df[df.split == "train"], sizes=(10, 20)))
    return df
