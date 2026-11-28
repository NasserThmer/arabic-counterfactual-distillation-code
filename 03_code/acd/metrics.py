"""Metrics of plan section 6, computed from long-format predictions.

Prediction rows (one per text): split, item_id, side (src | tgt | single), cluster_id, label,
logit0, logit1, pred.  Pairs have one 'src' and one 'tgt' row with the same item_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def macro_f1_from_counts(tp1, fp1, fn1, tp0, fp0, fn0):
    def f1(tp, fp, fn):
        d = 2 * tp + fp + fn
        return np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)
    return 0.5 * (f1(tp1, fp1, fn1) + f1(tp0, fp0, fn0))


def macro_f1(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    c = [((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(), ((p == 0) & (y == 1)).sum(),
         ((p == 0) & (y == 0)).sum(), ((p == 0) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum()]
    return float(macro_f1_from_counts(*c))


def pair_view(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per pair with both sides side by side."""
    s = pred[pred.side == "src"].set_index("item_id")
    t = pred[pred.side == "tgt"].set_index("item_id")
    v = s[["cluster_id", "label", "logit0", "logit1", "pred"]].join(
        t[["label", "logit0", "logit1", "pred"]], rsuffix="_tgt", how="inner")
    v["both_correct"] = (v.pred == v.label) & (v.pred_tgt == v.label_tgt)
    score_src = v.logit1 - v.logit0
    score_tgt = v.logit1_tgt - v.logit0_tgt
    margin = (2 * v.label - 1) * (score_src - score_tgt)
    v["rank_correct"] = margin > 0
    v["rank_tie"] = margin == 0
    return v


def compute(pred: pd.DataFrame) -> dict:
    """Metrics for one run on one split (percent)."""
    out = {"n_texts": int(len(pred)), "macro_f1": 100 * macro_f1(pred.label, pred.pred)}
    if (pred.side == "src").any():
        pv = pair_view(pred)
        out.update({
            "n_pairs": int(len(pv)),
            "both_correct": 100 * float(pv.both_correct.mean()),
            "rank_accuracy": 100 * float(pv.rank_correct.mean()),
            "rank_ties": int(pv.rank_tie.sum()),
            "macro_f1_src": 100 * macro_f1(pred[pred.side == "src"].label, pred[pred.side == "src"].pred),
            "macro_f1_tgt": 100 * macro_f1(pred[pred.side == "tgt"].label, pred[pred.side == "tgt"].pred),
        })
    return out


def cluster_stats(pred: pd.DataFrame) -> pd.DataFrame:
    """Sufficient statistics per cluster for the paired bootstrap (analysis.py)."""
    p = pred.assign(tp1=(pred.pred == 1) & (pred.label == 1), fp1=(pred.pred == 1) & (pred.label == 0),
                    fn1=(pred.pred == 0) & (pred.label == 1))
    p = p.assign(tp0=(p.pred == 0) & (p.label == 0), fp0=p.fn1, fn0=p.fp1)
    st = p.groupby("cluster_id")[["tp1", "fp1", "fn1", "tp0", "fp0", "fn0"]].sum().astype(float)
    if (pred.side == "src").any():
        pv = pair_view(pred)
        pc = pv.groupby("cluster_id").agg(pairs=("both_correct", "size"), both=("both_correct", "sum"),
                                          rank=("rank_correct", "sum")).astype(float)
        st = st.join(pc, how="left").fillna(0.0)
    return st
