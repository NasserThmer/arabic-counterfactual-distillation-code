import json

import numpy as np
import pandas as pd
import pytest
import torch

from acd import data as D
from acd import losses as L
from acd import metrics as M
from acd import projection as P
from acd import runs


# ------------------------------------------------------------------ runs
def test_run_id_format():
    from datetime import datetime
    assert runs.run_id("D", 384, 42, datetime(2026, 12, 10, 14, 32)) == "20261210-1432_D_b384_s42"
    assert runs.run_id("D", 384, 42, datetime(2026, 12, 10, 14, 32), lam=0.1) == "20261210-1432_D_b384_s42_l0.10"


def test_new_run_writes_config_and_never_collides(tmp_path):
    a = runs.new_run("development", "B", 384, 43, {"lambda": 0.1}, root=tmp_path)
    b = runs.new_run("development", "B", 384, 43, {"lambda": 0.1}, root=tmp_path)
    c = runs.new_run("development", "B", 384, 43, {"lambda": 0.25}, root=tmp_path)
    assert len({a, b, c}) == 3
    cfg = json.loads((a / "config.json").read_text(encoding="utf-8"))
    assert cfg["arm"] == "B" and cfg["lambda"] == 0.1 and (a / "env.json").exists()


def test_seed_rules(tmp_path):
    with pytest.raises(ValueError):
        runs.new_run("development", "A", 384, 101, {}, root=tmp_path)
    with pytest.raises(RuntimeError):            # no frozen_protocol.json yet
        runs.new_run("final", "A", 384, 101, {}, root=tmp_path)
    runs.new_run("smoke", "A", 384, 7, {}, root=tmp_path)


# ------------------------------------------------------------------ data
def test_validation_catches_problems():
    df = pd.DataFrame({"pair_id": ["1", "1"], "cluster_id": ["a", "a"], "split": ["train", "dev"],
                       "source_text": ["جميل", "x"], "target_text": ["جَميل", "y"],
                       "source_label": [1, 1], "target_label": [1, 0]})
    probs = " | ".join(D.validate_pairs(df))
    for s in ("duplicated pair_id", "not opposite", "identical after normalisation", "more than one split"):
        assert s in probs


def test_budgets_nested_and_cluster_whole(pairs_csv):
    tr = pairs_csv[pairs_csv.split == "train"]
    b = D.make_budgets(tr, sizes=(10, 20))
    small, mid, full = b[10], b[20], b[len(tr)]
    assert len(small) >= 10 and len(mid) >= 20 and set(small) <= set(mid) <= set(full)
    assert sorted(full) == sorted(tr.pair_id)
    cl = tr.set_index("pair_id").cluster_id
    for ids in (small, mid):
        inside = set(cl[ids])
        assert set(tr[tr.cluster_id.isin(inside)].pair_id) == set(ids)     # whole clusters only


@pytest.mark.parametrize("n_pos,n_neg,bs", [(13, 7, 8), (1, 9, 8), (9, 1, 8), (2, 3, 4), (17, 18, 8), (8, 0, 8)])
def test_batches_cover_once_and_no_singleton_class(n_pos, n_neg, bs):
    labels = np.array([1] * n_pos + [0] * n_neg)
    batches = D.make_batches(labels, bs, np.random.default_rng(0))
    allidx = np.concatenate(batches)
    assert sorted(allidx) == list(range(len(labels)))
    if n_pos != 1 and n_neg != 1:
        for b in batches:
            for y in (0, 1):
                assert (labels[b] == y).sum() != 1


def test_shuffled_partners():
    rng = np.random.default_rng(1)
    labels = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    clusters = np.array(["a", "b", "c", "a", "d", "e", "f", "g"])
    p = D.shuffled_partners(labels, clusters, rng)
    assert sorted(p) == list(range(8))
    assert np.all(p != np.arange(8)) and np.all(labels[p] == labels) and np.all(clusters[p] != clusters)


# ------------------------------------------------------------------ losses
def test_losses_match_hand_values():
    zs = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
    zt = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    y = torch.tensor([1, 0])
    # s_src = [2, -1], s_tgt = [-1, 1]; sign = [+1, -1]; margins 3 and 2
    want = 0.5 * (np.log1p(np.exp(1 - 3)) + np.log1p(np.exp(1 - 2)))
    assert abs(float(L.pair_loss(zs, zt, y, 1.0)) - want) < 1e-6
    assert float(L.kd_loss(zs, zt, zs, zt, 2.0)) < 1e-7          # KL(p || p) = 0
    assert float(L.kd_loss(zs, zt, zt, zs, 2.0)) > 0


# ------------------------------------------------------------------ projection
def test_projection_matches_dense_and_removes_conflict():
    rng = np.random.default_rng(3)
    for _ in range(200):
        G = rng.normal(size=(20, 2))
        g = rng.normal(size=20)
        d, mu = P.project_dense(g, G)
        assert np.all(G.T @ d >= -1e-8) and np.all(mu >= 0)
        pr = P.project(G.T @ G, G.T @ g, g @ g)
        assert np.allclose(pr.mu, mu)
        assert abs(pr.ratio - np.linalg.norm(d) / np.linalg.norm(g)) < 1e-8
        if np.all(G.T @ g >= 0):
            assert not pr.corrected and np.allclose(d, g)


# ------------------------------------------------------------------ metrics
def test_metrics_pairs():
    pred = pd.DataFrame({"split": "dev", "item_id": ["1", "1", "2", "2"], "side": ["src", "tgt", "src", "tgt"],
                         "cluster_id": ["a", "a", "b", "b"], "label": [1, 0, 0, 1],
                         "logit0": [0.0, 1.0, 1.0, 1.0], "logit1": [1.0, 0.0, 0.0, 0.5], "pred": [1, 0, 0, 0]})
    m = M.compute(pred)
    assert m["both_correct"] == 50.0 and m["rank_accuracy"] == 100.0 and m["n_pairs"] == 2
    st = M.cluster_stats(pred)
    assert st.loc["a", "both"] == 1 and st.loc["b", "both"] == 0


# ------------------------------------------------------------------ development decisions
def _dev_frame(rows):
    return pd.DataFrame([{"split": "dev", "budget": 384, "seed": s, "arm": a, "lambda": l, "macro_f1": v}
                         for a, l, s, v in rows])


def test_select_lambda_takes_smallest_within_tolerance():
    from acd import analysis as A
    rows = []
    for s in range(5):
        rows += [("A", 0.0, s, 80), ("C", 0.0, s, 81),
                 ("B", 0.05, s, 81.00), ("D", 0.05, s, 82.00),     # mean 81.50
                 ("B", 0.10, s, 81.10), ("D", 0.10, s, 82.10),     # mean 81.60 (best)
                 ("B", 0.25, s, 80.00), ("D", 0.25, s, 80.00)]
    lam, table = A.select_lambda(_dev_frame(rows), 384)
    assert lam == 0.05 and 0.0 in table.index
    lam2, _ = A.select_lambda(_dev_frame(rows), 384, tolerance=0.05)
    assert lam2 == 0.10


def test_csgd_gate():
    from acd import analysis as A
    rows = []
    for s, gain in enumerate([2, 2, 2, 2, -1]):
        rows += [("D", 0.1, s, 80), ("CSGD", 0.1, s, 80 + gain), ("KD_norm_matched", 0.1, s, 80),
                 ("CSGD_shuffled", 0.1, s, 80)]
    g = A.csgd_gate(_dev_frame(rows), 384, 0.1)
    assert g["include"] and g["seeds_positive"] == 4
    rows = [r if r[0] != "KD_norm_matched" else (r[0], r[1], r[2], 90) for r in rows]
    assert not A.csgd_gate(_dev_frame(rows), 384, 0.1)["include"]


def test_prepare_build_pairs():
    from acd import prepare as Pr
    raw = pd.DataFrame({"orig": ["الفيلم جميل", "الفيلم جميل", "المطعم سيء"], "cf": ["الفيلم سيء", "الفيلم ممل", "المطعم رائع"],
                        "lab": ["positive", "positive", "negative"]})
    p = Pr.build_pairs(raw, Pr.ColumnMap("orig", "cf", "lab"), "maaks", split="train")
    assert list(p.target_label) == [0, 0, 1] and p.cluster_id.nunique() == 2
    assert D.validate_pairs(p) == []


def test_linear_schedule_warms_up_and_decays():
    import torch
    from acd import train as TR
    p = [torch.nn.Parameter(torch.zeros(1))]
    opt = TR._optimizer(p, 1.0, 0.0)
    o = {"scheduler": "linear", "warmup_ratio": 0.1, "epochs": 2, "batch_pairs": 8}
    sch = TR._scheduler(opt, o, 400)            # 50 batches x 2 epochs = 100 steps, 10 warm-up
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sch.step()
    assert lrs[0] < lrs[9] <= 1.0 and abs(max(lrs) - 1.0) < 0.1 and lrs[-1] < 0.02
    assert TR._scheduler(opt, {**o, "scheduler": "none"}, 400) is None


def test_budgets_can_start_from_a_legacy_sample(pairs_csv):
    tr = pairs_csv[pairs_csv.split == "train"].reset_index(drop=True)
    first = D.legacy_sample(tr, 10, 42)
    b = D.make_budgets(tr, sizes=(10, 20), first_ids=first)
    assert set(first) <= set(b[10]) and set(b[10]) <= set(b[20])
    front = set(tr[tr.cluster_id.isin(set(tr.set_index("pair_id").cluster_id[first]))].pair_id)
    assert set(b[10]) == front           # exactly the legacy pairs, plus cluster mates
