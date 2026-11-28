"""End-to-end checks on a tiny random BERT (CPU)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from acd import analysis as A
from acd import config as C
from acd import data as D
from acd import experiment as X
from acd import models
from acd import train as TR


@pytest.fixture(scope="module")
def setup(pairs_csv, tiny_overrides):
    tr = D.load_budget(20, pairs_csv)
    cfg = C.load("D", tiny_overrides)
    tok = models.load_tokenizer(cfg)
    enc, rep = D.encode_pairs(tr, tok, cfg["model"]["max_length"])
    torch.manual_seed(0)
    ts, tt = torch.randn(len(tr), 2), torch.randn(len(tr), 2)
    return tiny_overrides, enc, rep, ts, tt


def _train(arm, setup, lam, seed=42, epochs=1):
    ov, enc, _, ts, tt = setup
    cfg = C.load(arm, {**ov, "optim": {**ov["optim"], "epochs": epochs}})
    m = models.build_student(cfg, seed)
    res = TR.train_student(m, enc, cfg, seed, lam, ts, tt)
    return m, res


def _same(m1, m2):
    return all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))


def test_student_architecture(setup):
    ov = setup[0]
    m = models.build_student(C.load("A", ov), 42)
    assert m.config.num_hidden_layers == 6 and len(m.bert.encoder.layer) == 6
    assert not any(p.requires_grad for p in m.bert.embeddings.parameters())


def test_lambda_zero_equivalences(setup):
    """Plan check: B at lambda 0 must reproduce A exactly, and D at lambda 0 must reproduce C."""
    a, _ = _train("A", setup, 0.0)
    b, _ = _train("B", setup, 0.0)
    c, _ = _train("C", setup, 0.0)
    d, _ = _train("D", setup, 0.0)
    assert _same(a, b) and _same(c, d) and not _same(a, c)


def test_pair_loss_changes_training(setup):
    a, _ = _train("A", setup, 0.0)
    b, _ = _train("B", setup, 0.25)
    assert not _same(a, b)


def test_csgd_logs_and_reduces_to_d_without_teacher_conflict(setup):
    m, res = _train("CSGD", setup, 0.1)
    log = pd.DataFrame(res.log)
    assert {"groups", "groups_in_conflict", "mean_norm_ratio", "min_residual_after"} <= set(log.columns)
    assert (log.min_residual_after > -1e-6).all()         # no constraint left violated
    d, _ = _train("D", setup, 0.1)
    assert not _same(m, d)
    for arm in ("CSGD_shuffled", "CSGD_ce_both", "KD_norm_matched"):
        other, _ = _train(arm, setup, 0.1)
        assert not _same(m, other), f"{arm} trained exactly like CSGD"


def test_csgd_gradient_equals_d_when_beta_is_zero(setup, monkeypatch):
    """With beta = 0 the treated KD direction is multiplied by zero, so the first CSGD update
    must carry the same gradient as D (up to float rounding; Adam later amplifies rounding,
    so trained weights are not compared)."""
    ov, enc, _, ts, tt = setup
    grads, orig = {}, torch.optim.AdamW.step
    for arm in ("D", "CSGD"):
        seen = []

        def step(self, *a, **k):
            if not seen:
                seen.append([p.grad.clone() for p in self.param_groups[0]["params"]])
            return orig(self, *a, **k)
        monkeypatch.setattr(torch.optim.AdamW, "step", step)
        cfg = C.load(arm, {**ov, "loss": {"beta_kd": 0.0}})
        TR.train_student(models.build_student(cfg, 42), enc, cfg, 42, 0.1, ts, tt)
        grads[arm] = seen[0]
    scale = max(float(g.abs().max()) for g in grads["D"])
    assert max(float((a - b).abs().max()) for a, b in zip(grads["D"], grads["CSGD"])) < 1e-5 * scale


def test_end_to_end_runs_and_analysis(pairs_csv, tiny_overrides, root):
    for seed in (42, 43):
        for arm, lam in (("A", 0), ("B", 0.1), ("C", 0), ("D", 0.1)):
            X.run_student("development", arm, 20, seed, lam, overrides=tiny_overrides, df=pairs_csv)
    again = X.run_student("development", "A", 20, 42, 0, overrides=tiny_overrides, df=pairs_csv)
    assert (again / "metrics.json").exists()
    runs_ = list((root / "04_outputs" / "development").iterdir())
    assert len(runs_) == 8                                  # the repeat was skipped
    for f in ("config.json", "env.json", "train_log.csv", "predictions.csv", "cost.json",
              "metrics.json", "tokenisation_report.json"):
        assert (again / f).exists()
    assert list((root / "04_outputs" / "cache" / "teacher").glob("*.json"))
    dev = A.collect("development")
    assert set(dev.arm) == {"A", "B", "C", "D"} and (dev.split == "dev").all()
    tab = A.primary_contrasts("development", 20, "dev", 0.1, n_boot=200)
    assert list(tab.contrast) == ["B-A", "D-C", "(D-C)-(B-A)"]
    assert (tab.lo_95 <= tab.estimate + 1e-9).all() and (tab.estimate <= tab.hi_95 + 1e-9).all()
    tex = A.latex_main_table(dev, 0.1)
    assert "MSA dev" in tex
    A.plot_contrasts(tab.assign(metric="macro_f1"), root / "06_figures" / "t.png")
    full = A.contrast_table("development", [20], ["dev"], 0.1, secondary_budget=20, n_boot=100)
    assert len(full) == 9 and (full.family == "primary").all()     # no shuffle runs -> no secondary rows
    err = A.error_table("development", 20, "dev", 0.1)
    assert {"both_correct_seeds_A", "D_minus_C", "source_text"} <= set(err.columns)
    assert err.both_correct_seeds_A.between(0, 2).all()


def test_final_stage_needs_frozen_protocol_and_scores_tests(pairs_csv, tiny_overrides, root):
    from acd import paths
    with pytest.raises(RuntimeError):
        X.run_student("final", "A", 20, 101, 0, overrides=tiny_overrides, df=pairs_csv)
    paths.FROZEN_PROTOCOL.write_text(json.dumps({"test_splits": ["test_msa", "test_dialect"], "singles": ["toy"],
                                                 "optim": {"epochs": 1}}), encoding="utf-8")
    singles = pairs_csv[pairs_csv.split == "test_dialect"].head(6)
    pd.DataFrame({"text_id": singles.pair_id, "cluster_id": singles.cluster_id, "text": singles.source_text,
                  "label": singles.source_label}).to_csv(paths.PROCESSED / "singles_toy.csv", index=False)
    out = X.run_student("final", "A", 20, 101, 0, overrides=tiny_overrides, df=pairs_csv)
    assert X.verify_run(out)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert {"dev", "test_msa", "test_dialect", "single_toy"} <= set(m)
    paths.FROZEN_PROTOCOL.write_text(json.dumps({"optim": {"epochs": 2}}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        X.run_student("final", "B", 20, 101, 0.1, overrides=tiny_overrides, df=pairs_csv)
    paths.FROZEN_PROTOCOL.unlink()


def test_equivalence_check_and_smoke(pairs_csv, tiny_overrides):
    r = X.equivalence_check(20, 42, steps=2, df=pairs_csv, overrides=tiny_overrides)
    assert r == {"B-A": 0.0, "D-C": 0.0}
    out = X.run_student("smoke", "CSGD", 20, 7, 0.1, overrides={**tiny_overrides, "optim": {**tiny_overrides["optim"], "max_steps": 2}},
                        df=pairs_csv)
    assert len(pd.read_csv(out / "train_log.csv")) == 2 and X.verify_run(out)


def test_tiny_model_learns_the_toy_task(pairs_csv, tiny_overrides):
    """Guards against silent pipeline faults (label or side misalignment): with enough steps the
    toy sentiment words must be learnt, on both sides of the dev pairs."""
    from acd import metrics as M
    ov = {**tiny_overrides, "optim": {**tiny_overrides["optim"], "epochs": 15, "lr_student": 3e-4}}
    cfg = C.load("B", ov)
    tok = models.load_tokenizer(cfg)
    enc, _ = D.encode_pairs(pairs_csv[pairs_csv.split == "train"], tok, 16)
    m = models.build_student(cfg, 42)
    TR.train_student(m, enc, cfg, 42, 0.25)
    dv, _ = D.encode_pairs(pairs_csv[pairs_csv.split == "dev"], tok, 16)
    r = M.compute(X._pair_predictions(m, dv, "dev"))
    assert r["macro_f1"] > 80 and r["both_correct"] > 60, r
