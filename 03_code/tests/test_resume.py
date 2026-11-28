"""Checkpoint / resume: a run cut off mid-way and resumed must end exactly where an uninterrupted run ends."""
import json

import pandas as pd
import pytest
import torch

from acd import checkpoint as CK
from acd import config as C
from acd import data as D
from acd import experiment as X
from acd import models, paths
from acd import train as TR


class Cut(Exception):
    pass


@pytest.fixture(scope="module")
def enc_and_teacher(pairs_csv, tiny_overrides):
    tr = D.load_budget(20, pairs_csv)
    cfg = C.load("D", tiny_overrides)
    enc, _ = D.encode_pairs(tr, models.load_tokenizer(cfg), cfg["model"]["max_length"])
    torch.manual_seed(0)
    return enc, torch.randn(len(tr), 2), torch.randn(len(tr), 2)


def _cfg(arm, ov):
    return C.load(arm, {**ov, "optim": {**ov["optim"], "epochs": 2}})


@pytest.mark.parametrize("arm,cut_at", [("D_shuffle", 3), ("CSGD", 2), ("A", 5)])
def test_resumed_student_equals_uninterrupted(arm, cut_at, enc_and_teacher, tiny_overrides, tmp_path):
    enc, ts, tt = enc_and_teacher
    cfg, lam, seed = _cfg(arm, tiny_overrides), 0.25, 42
    ref = models.build_student(cfg, seed)
    ref_res = TR.train_student(ref, enc, cfg, seed, lam, ts, tt)

    ck = CK.Checkpointer("run", "fp", every_minutes=0, directory=tmp_path)
    count = {"n": 0}

    def stop():
        count["n"] += 1
        if count["n"] == cut_at:
            raise Cut

    m1 = models.build_student(cfg, seed)
    with pytest.raises(Cut):
        TR.train_student(m1, enc, cfg, seed, lam, ts, tt, ckpt=ck, on_step=stop)
    assert ck.path.exists()
    # the checkpoint is written after the step's callback, so it holds cut_at - 1 steps
    m2 = models.build_student(cfg, seed)
    res = TR.train_student(m2, enc, cfg, seed, lam, ts, tt, ckpt=ck)
    assert res.resumed_from == cut_at - 1 and res.steps == ref_res.steps
    assert all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), m2.state_dict().values()))
    assert pd.DataFrame(res.log).equals(pd.DataFrame(ref_res.log))


def test_resumed_teacher_equals_uninterrupted(enc_and_teacher, tiny_overrides, tmp_path):
    enc = enc_and_teacher[0]
    cfg = _cfg("C", tiny_overrides)
    ref = models.build_teacher(cfg, 42)
    TR.train_teacher(ref, enc, cfg, 42)
    ck = CK.Checkpointer("t", "fp", every_minutes=0, directory=tmp_path)
    n = {"k": 0}

    def stop():
        n["k"] += 1
        if n["k"] == 4:
            raise Cut
    with pytest.raises(Cut):
        TR.train_teacher(models.build_teacher(cfg, 42), enc, cfg, 42, ckpt=ck, on_step=stop)
    m = models.build_teacher(cfg, 42)
    TR.train_teacher(m, enc, cfg, 42, ckpt=ck)
    assert all(torch.equal(a, b) for a, b in zip(ref.state_dict().values(), m.state_dict().values()))


def test_checkpoint_with_other_settings_is_ignored(tmp_path):
    a = CK.Checkpointer("x", "fp1", every_minutes=0, directory=tmp_path)
    a.save({"steps": 1})
    assert CK.Checkpointer("x", "fp2", directory=tmp_path).load() is None
    assert CK.Checkpointer("x", "fp1", directory=tmp_path).load()["steps"] == 1
    a.path.write_bytes(b"truncated")          # a disconnect during the write
    assert a.load() is None
    a.clear()
    assert not a.path.exists()


def test_interrupted_run_reuses_its_folder_and_logs(pairs_csv, tiny_overrides, monkeypatch):
    ov = {**tiny_overrides, "runtime": {"checkpoint_minutes": 0}}
    calls = {"n": 0}
    real = X._Overall.tick

    def cut(units):
        calls["n"] += 1
        if calls["n"] == 3:
            raise Cut
        real(units)
    monkeypatch.setattr(X._Overall, "tick", staticmethod(cut))
    with pytest.raises(Cut):
        X.run_student("smoke", "B", 20, 44, 0.10, overrides=ov, df=pairs_csv)
    monkeypatch.setattr(X._Overall, "tick", staticmethod(real))
    half = [d for d in (paths.OUTPUTS / "smoke").iterdir() if "_B_b20_s44" in d.name]
    assert len(half) == 1 and not (half[0] / "metrics.json").exists()
    out = X.run_student("smoke", "B", 20, 44, 0.10, overrides=ov, df=pairs_csv)
    assert out == half[0] and X.verify_run(out)
    assert json.loads((out / "cost.json").read_text())["resumed_from_step"] == 2
    assert not list(CK.ckpt_dir().glob("smoke_B_b20_s44*"))      # cleared when done
    log = pd.read_csv(paths.OUTPUTS / "run_log.csv")
    mine = log[log.run == out.name].event.tolist()
    assert mine == ["start", "failed", "start", "resumed", "done"]


def test_plan_grid_counts_remaining_work(pairs_csv, tiny_overrides):
    jobs, units = X.plan_grid("development", ["A", "B"], [20], [45], [0.05, 0.10], tiny_overrides, pairs_csv)
    assert len(jobs) == 3 and units > 0 and not any(j["done"] for j in jobs)
