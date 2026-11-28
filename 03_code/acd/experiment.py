"""One function per unit of work, each writing a complete run folder under 04_outputs.

A run that already finished (metrics.json with status 'done' and the same arm, budget, seed and
lambda) is skipped, so a notebook can simply be re-run after a Colab disconnect. A run that was
cut off mid-way reuses its folder and continues from its last checkpoint (acd.checkpoint).
Every start, resume, finish and failure is appended to 04_outputs/run_log.csv.
"""
from __future__ import annotations

import csv
import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from . import checkpoint as CK
from . import config as C
from . import data as D
from . import metrics as M
from . import models, paths, runs
from . import train as TR

ZERO_LAMBDA_ARMS = ("A", "C")


def _budget_df(budget, df):
    train = D.load_budget(budget, df)
    return train, len(train)


def nominal_budget(budget, df) -> int:
    """The label used in run folders and tables: 384, 899 or the full training size. The actual
    number of pairs (whole clusters, so it can exceed the nominal size slightly) is n_train."""
    return int((df.split == "train").sum()) if budget in ("full", None) else int(budget)


RUN_FILES = ("config.json", "env.json", "train_log.csv", "predictions.csv", "cost.json", "metrics.json")


def _read_json(f: Path):
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def write_atomic(f: Path, text: str) -> None:
    """Write to a temporary file, then rename: a disconnect never leaves half a file."""
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, f)


def _same_run(c: dict, arm, budget, seed, lam) -> bool:
    return (c.get("arm"), c.get("budget"), c.get("seed")) == (arm, budget, seed) \
        and abs(float(c.get("lambda", 0.0)) - lam) < 1e-12


def find_run(stage: str, arm: str, budget: int, seed: int, lam: float, root: Path | None = None):
    """The finished run folder for this unit of work (all files present, status 'done'), or None."""
    base = (root or paths.OUTPUTS) / stage
    if not base.exists():
        return None
    for d in sorted(base.iterdir()):
        c, m = _read_json(d / "config.json"), _read_json(d / "metrics.json")
        if c and m and m.get("status") == "done" and _same_run(c, arm, budget, seed, lam) \
                and all((d / f).exists() for f in RUN_FILES):
            return d
    return None


def _unfinished_run(stage: str, arm: str, budget: int, seed: int, lam: float, cfg: dict):
    """A folder left by a run that was cut off (same unit of work and settings, no metrics yet)."""
    base = paths.OUTPUTS / stage
    if not base.exists():
        return None
    for d in sorted(base.iterdir(), reverse=True):
        c = _read_json(d / "config.json")
        if c and _same_run(c, arm, budget, seed, lam) and not (d / "metrics.json").exists() \
                and all(c.get(k) == cfg.get(k) for k in ("model", "optim", "loss", "n_train")):
            return d
    return None


def log_event(stage: str, run: str, event: str, seconds: float | None = None, note: str = "") -> None:
    """One line per start / resume / done / failed in 04_outputs/run_log.csv."""
    f = paths.OUTPUTS / "run_log.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    new = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if new:
            w.writerow(["time", "stage", "run", "event", "seconds", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), stage, run, event,
                    "" if seconds is None else round(seconds, 1), note[:300]])


def _ckpt(name: str, cfg: dict, *parts):
    """Checkpointer for one unit of work; None in smoke mode (two steps, nothing to save)."""
    if cfg["optim"].get("max_steps"):
        return None
    shared = {k: cfg[k] for k in ("model", "optim", "loss", "use_teacher", "use_pair") if k in cfg}
    return CK.Checkpointer(name, CK.fingerprint(shared, cfg.get("shuffle_pairs"), cfg.get("direction"), *parts),
                           every_minutes=cfg.get("runtime", {}).get("checkpoint_minutes", 5))


class _Overall:
    """Overall progress bar for run_grid, in work units (one plain student step = 1)."""
    bar = None

    @classmethod
    def tick(cls, units: float):
        if cls.bar is not None:
            cls.bar.update(units)

    @classmethod
    def shrink(cls, units: float):
        """A resumed run has less work left than planned."""
        if cls.bar is not None and units:
            cls.bar.total = max(cls.bar.n, cls.bar.total - units)
            cls.bar.refresh()


STEP_COST = {"student": 1.0, "csgd": 3.0, "teacher": 2.0}   # rough relative time per step on a T4


def _student_cost(cfg: dict) -> float:
    return STEP_COST["csgd"] if cfg.get("direction", "plain") != "plain" else STEP_COST["student"]


# ------------------------------------------------------------------ teacher
def teacher_cache_file(budget_n: int, seed: int, tag: str = "") -> Path:
    """tag='smoke' keeps two-step teachers away from the real cache."""
    return paths.CACHE / "teacher" / f"teacher_b{budget_n}_s{seed}{'_' + tag if tag else ''}.pt"


def get_teacher_logits(budget, seed: int, cfg: dict | None = None, df=None, tag: str = ""):
    """Cached teacher logits on the budget's training pairs; trains the teacher if missing.
    Also writes the teacher's dev metrics next to the cache (report the teacher's strength)."""
    df = df if df is not None else D.load_pairs()
    train, n = _budget_df(budget, df)
    f = teacher_cache_file(n, seed, tag)
    if f.exists():
        obj = torch.load(f, weights_only=False)
        if obj["pair_ids"] != train.pair_id.astype(str).tolist():
            raise RuntimeError(f"{f} does not match the current budget file; delete it and re-run")
        return obj["src"], obj["tgt"]
    cfg = cfg or C.load("C")
    tok = models.load_tokenizer(cfg)
    enc, _ = D.encode_pairs(train, tok, cfg["model"]["max_length"])
    teacher = models.build_teacher(cfg, seed)
    name = f.stem
    ck = _ckpt(name, cfg, enc.pair_ids, seed)
    w = STEP_COST["teacher"]
    t_start = time.time()
    log_event("teacher", name, "start")
    try:
        res = TR.train_teacher(teacher, enc, cfg, seed, ckpt=ck, on_step=lambda: _Overall.tick(w),
                               desc=f"teacher b{n} s{seed}")
    except BaseException as e:
        log_event("teacher", name, "failed", time.time() - t_start, f"{type(e).__name__}: {e}")
        raise
    if res.resumed_from:
        log_event("teacher", name, "resumed", note=f"from step {res.resumed_from}")
    src, tgt = TR.predict_pairs(teacher, enc, TR.device())
    dev_df = df[df.split == "dev"]
    dev_enc, _ = D.encode_pairs(dev_df, tok, cfg["model"]["max_length"])
    dev_pred = _pair_predictions(teacher, dev_enc, "dev")
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    torch.save({"pair_ids": enc.pair_ids, "src": src, "tgt": tgt}, tmp)
    os.replace(tmp, f)
    info = {"budget": n, "seed": seed, "train_seconds": res.seconds, "peak_mem_mb": res.peak_mem_mb,
            "params": models.count_parameters(teacher), "dev": M.compute(dev_pred)}
    f.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log_event("teacher", name, "done", res.seconds, f"dev macro_f1 {info['dev'].get('macro_f1', float('nan')):.2f}")
    if ck is not None:
        ck.clear()
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return src, tgt


# ------------------------------------------------------------------ predictions
def _pair_predictions(model, enc: D.EncodedPairs, split: str) -> pd.DataFrame:
    src, tgt = TR.predict_pairs(model, enc, TR.device())
    rows = []
    for side, z, lab in (("src", src, enc.labels), ("tgt", tgt, 1 - enc.labels)):
        rows.append(pd.DataFrame({"split": split, "item_id": enc.pair_ids, "side": side,
                                  "cluster_id": enc.cluster_ids, "label": lab,
                                  "logit0": z[:, 0].numpy(), "logit1": z[:, 1].numpy(),
                                  "pred": z.argmax(1).numpy()}))
    return pd.concat(rows, ignore_index=True)


def _single_predictions(model, df: pd.DataFrame, tok, max_length: int, split: str) -> pd.DataFrame:
    inputs = dict(tok(df["text"].astype(str).tolist(), truncation=True, max_length=max_length,
                      padding="max_length", return_tensors="pt"))
    z = TR.predict_texts(model, inputs, TR.device())
    return pd.DataFrame({"split": split, "item_id": df["text_id"].astype(str), "side": "single",
                         "cluster_id": df["cluster_id"].astype(str), "label": df["label"].astype(int),
                         "logit0": z[:, 0].numpy(), "logit1": z[:, 1].numpy(), "pred": z.argmax(1).numpy()})


# ------------------------------------------------------------------ frozen protocol
def _check_frozen(cfg: dict) -> dict:
    """Final runs read the test list from frozen_protocol.json and refuse if the data or the
    shared settings changed after freezing."""
    from . import prepare
    fp = json.loads(paths.FROZEN_PROTOCOL.read_text(encoding="utf-8"))
    want = fp.get("pairs_sha256")
    if want and prepare.sha256(paths.PROCESSED / "pairs.csv") != want:
        raise RuntimeError("pairs.csv changed after the protocol was frozen")
    for key in ("model", "optim", "loss"):
        if key in fp and fp[key] != {k: cfg[key][k] for k in fp[key]}:
            raise RuntimeError(f"config section {key!r} differs from frozen_protocol.json")
    return fp


# ------------------------------------------------------------------ student run
def run_student(stage: str, arm: str, budget, seed: int, lam: float = 0.0, overrides: dict | None = None,
                force: bool = False, df=None) -> Path:
    if arm in ZERO_LAMBDA_ARMS:
        lam = 0.0
    cfg = C.load(arm, overrides)
    df = df if df is not None else D.load_pairs()
    train, n = _budget_df(budget, df)
    nb = nominal_budget(budget, df)
    done = find_run(stage, arm, nb, seed, lam)
    if done and not force:
        print(f"skip (done): {done.name}")
        return done
    full_cfg = {**cfg, "lambda": lam, "n_train": n}
    out = None if force else _unfinished_run(stage, arm, nb, seed, lam, full_cfg)
    out = out or runs.new_run(stage, arm, nb, seed, full_cfg)
    t_start = time.time()
    log_event(stage, out.name, "start")
    try:
        return _run_student_body(stage, arm, budget, seed, lam, cfg, df, train, n, out, t_start)
    except BaseException as e:
        log_event(stage, out.name, "failed", time.time() - t_start, f"{type(e).__name__}: {e}")
        if isinstance(e, torch.cuda.OutOfMemoryError):
            print("GPU out of memory: Runtime > Restart session, then Run all (finished runs are skipped).")
        raise


def _run_student_body(stage, arm, budget, seed, lam, cfg, df, train, n, out, t_start) -> Path:
    tok = models.load_tokenizer(cfg)
    enc, report = D.encode_pairs(train, tok, cfg["model"]["max_length"])
    (out / "tokenisation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    ts = tt = None
    if cfg["use_teacher"]:
        ts, tt = get_teacher_logits(budget, seed, cfg, df, tag="smoke" if stage == "smoke" else "")
    student = models.build_student(cfg, seed)
    nb = nominal_budget(budget, df)
    ck = _ckpt(f"{stage}_{arm}_b{nb}_s{seed}_l{lam:.2f}", cfg, stage, arm, nb, seed, lam,
               enc.pair_ids, None if ts is None else float(ts.sum()))
    w = _student_cost(cfg)
    lam_txt = f" λ={lam:.2f}" if lam else ""
    res = TR.train_student(student, enc, cfg, seed, lam, ts, tt, ckpt=ck, on_step=lambda: _Overall.tick(w),
                           desc=f"{arm} b{nb} s{seed}{lam_txt}")
    if res.resumed_from:
        _Overall.shrink(w * res.resumed_from)
        log_event(stage, out.name, "resumed", note=f"from step {res.resumed_from}")
    pd.DataFrame(res.log).to_csv(out / "train_log.csv", index=False)

    frozen = _check_frozen(cfg) if stage == "final" else {}
    splits = ["dev"] + [s for s in frozen.get("test_splits", []) if (df.split == s).any()]
    preds, metrics = [], {}
    for s in splits:
        e, _ = D.encode_pairs(df[df.split == s], tok, cfg["model"]["max_length"])
        p = _pair_predictions(student, e, s)
        preds.append(p)
        metrics[s] = M.compute(p)
    if stage == "final":
        for name in frozen.get("singles", []):
            p = _single_predictions(student, D.load_singles(name), tok, cfg["model"]["max_length"], f"single_{name}")
            preds.append(p)
            metrics[f"single_{name}"] = M.compute(p)
    pd.concat(preds).to_csv(out / "predictions.csv", index=False)
    cost = {"train_seconds": res.seconds, "steps": res.steps, "peak_mem_mb": res.peak_mem_mb,
            "params": models.count_parameters(student), "resumed_from_step": res.resumed_from}
    (out / "cost.json").write_text(json.dumps(cost, indent=2), encoding="utf-8")
    write_atomic(out / "metrics.json", json.dumps({"status": "done", **metrics}, indent=2))   # written last = done
    if ck is not None:
        ck.clear()
    f1 = metrics.get("dev", {}).get("macro_f1")
    log_event(stage, out.name, "done", time.time() - t_start, f"dev macro_f1 {f1:.2f}" if f1 is not None else "")
    if stage != "smoke":
        print(f"done: {out.name}  ({time.time() - t_start:.0f} s" + (f", dev Macro-F1 {f1:.2f})" if f1 is not None else ")"))
    del student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def check_gpu(stage: str) -> None:
    """Development and final runs need a GPU (set ACD_ALLOW_CPU=1 to run on CPU anyway)."""
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU {torch.cuda.get_device_name(0)}: {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
        if free < 4 * 2**30:
            print("warning: less than 4 GB free on the GPU; Runtime > Restart session frees it")
    elif stage in ("development", "final") and not os.environ.get("ACD_ALLOW_CPU"):
        raise RuntimeError("No GPU. Runtime > Change runtime type > T4 GPU > Save, then Run all.")


def plan_grid(stage: str, arms, budgets, seeds, lambdas=(0.0,), overrides: dict | None = None, df=None):
    """(jobs, units_left): the units of work in a grid, and the work still to do (finished runs and
    cached teachers excluded), used for the overall progress bar and its remaining time."""
    df = df if df is not None else D.load_pairs()
    jobs, units, teachers = [], 0.0, set()
    for budget in budgets:
        train, n = _budget_df(budget, df)
        nb = nominal_budget(budget, df)
        for seed in seeds:
            for arm in arms:
                cfg = C.load(arm, overrides)
                steps = TR.planned_steps(n, cfg["optim"])
                for lam in ((0.0,) if arm in ZERO_LAMBDA_ARMS else lambdas):
                    done = find_run(stage, arm, nb, seed, lam) is not None
                    jobs.append({"arm": arm, "budget": budget, "seed": seed, "lambda": lam, "done": done})
                    if done:
                        continue
                    units += steps * _student_cost(cfg)
                    if cfg["use_teacher"] and (n, seed) not in teachers \
                            and not teacher_cache_file(n, seed, "smoke" if stage == "smoke" else "").exists():
                        teachers.add((n, seed))
                        units += steps * STEP_COST["teacher"]
    return jobs, units


def run_grid(stage: str, arms, budgets, seeds, lambdas=(0.0,), progress: bool = True, **kw) -> list[Path]:
    """All combinations; A and C are run once (lambda 0) whatever the lambda list.
    Shows an overall progress bar with the remaining time, and one bar per run."""
    check_gpu(stage)
    df = D.load_pairs()
    jobs, units = plan_grid(stage, arms, budgets, seeds, lambdas, kw.get("overrides"), df)
    n_done = sum(j["done"] for j in jobs)
    print(f"{stage}: {len(jobs)} runs in this grid, {n_done} already done, {len(jobs) - n_done} to run")
    if progress and units:
        from tqdm.auto import tqdm
        _Overall.bar = tqdm(total=units, desc=f"{stage} overall", unit="u", dynamic_ncols=True,
                            bar_format="{l_bar}{bar}| {percentage:3.0f}% [{elapsed}<{remaining}]")
    outs = []
    try:
        for j in jobs:
            outs.append(run_student(stage, j["arm"], j["budget"], j["seed"], j["lambda"], df=df, **kw))
    finally:
        if _Overall.bar is not None:
            _Overall.bar.close()
            _Overall.bar = None
    return outs


# ------------------------------------------------------------------ phase A checks
def equivalence_check(budget=384, seed: int = 42, steps: int = 2, df=None, overrides: dict | None = None) -> dict:
    """Plan phase A step 2 with the real checkpoint: B(lambda=0) == A and D(lambda=0) == C after
    `steps` updates, same seed and batches. Returns max absolute weight difference per pair."""
    df = df if df is not None else D.load_pairs()
    train, n = _budget_df(budget, df)
    ov = C._merge(overrides or {}, {"optim": {"max_steps": steps}})
    tok = models.load_tokenizer(C.load("A", ov))
    enc, _ = D.encode_pairs(train, tok, C.load("A", ov)["model"]["max_length"])
    ts, tt = get_teacher_logits(budget, seed, C.load("C", ov), df, tag="smoke")
    out = {}
    for a, b in (("A", "B"), ("C", "D")):
        ms = []
        for arm in (a, b):
            cfg = C.load(arm, ov)
            m = models.build_student(cfg, seed)
            TR.train_student(m, enc, cfg, seed, 0.0, ts, tt)
            ms.append(m.state_dict())
        out[f"{b}-{a}"] = max(float((ms[0][k].float() - ms[1][k].float()).abs().max()) for k in ms[0])
    return out


def verify_run(run_dir: Path, tol: float = 1e-9) -> bool:
    """Plan phase A step 3: recompute every metric from predictions.csv and compare with metrics.json."""
    p = pd.read_csv(run_dir / "predictions.csv", dtype={"item_id": str, "cluster_id": str})
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for split, g in p.groupby("split"):
        again = M.compute(g)
        for k, v in again.items():
            if abs(float(v) - float(m[split][k])) > tol:
                raise AssertionError(f"{run_dir.name} {split} {k}: {v} != {m[split][k]}")
    return True
