"""Training loops: teacher (CE on both sides) and student (arms A-D, shuffles, CSGD and controls).

Every arm within a seed shares: the student initialisation, the batch order, the teacher logits
and the training sample. Only the objective (and, for CSGD, the direction of the KD gradient)
changes. Two independent random streams are used so that the shuffled-partner draws never
change the batch order: np.random.default_rng([seed, 0]) for batches and [seed, 1] for partners.
"""
from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import checkpoint as CK
from . import losses as L
from .data import EncodedPairs, make_batches, shuffled_partners
from .projection import project

DIRECTIONS = ("plain", "csgd", "csgd_shuffled", "csgd_ce_both", "kd_norm_matched")
_BLOCK = re.compile(r"\.layer\.(\d+)\.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batch_inputs(enc: EncodedPairs, idx: np.ndarray, dev: torch.device) -> dict:
    """Sources then targets of the same pairs in one forward pass (2B rows)."""
    t = torch.as_tensor(idx, dtype=torch.long)
    return {k: torch.cat([enc.src[k][t], enc.tgt[k][t]]).to(dev) for k in enc.src}


@torch.no_grad()
def predict_pairs(model, enc: EncodedPairs, dev: torch.device, batch_texts: int = 128):
    """Returns (src_logits, tgt_logits) as float32 CPU tensors of shape (N, 2)."""
    model.eval()
    outs = {"src": [], "tgt": []}
    for side, inputs in (("src", enc.src), ("tgt", enc.tgt)):
        n = inputs["input_ids"].shape[0]
        for i in range(0, n, batch_texts):
            batch = {k: v[i:i + batch_texts].to(dev) for k, v in inputs.items()}
            outs[side].append(model(**batch).logits.float().cpu())
    return torch.cat(outs["src"]), torch.cat(outs["tgt"])


@torch.no_grad()
def predict_texts(model, inputs: dict, dev: torch.device, batch_texts: int = 128) -> torch.Tensor:
    model.eval()
    out = []
    n = inputs["input_ids"].shape[0]
    for i in range(0, n, batch_texts):
        out.append(model(**{k: v[i:i + batch_texts].to(dev) for k, v in inputs.items()}).logits.float().cpu())
    return torch.cat(out)


# ------------------------------------------------------------------ parameter groups for CSGD
def parameter_groups(model):
    """One group per transformer block plus 'head' (pooler + classifier); frozen params skipped."""
    params, gidx, names, lookup = [], [], [], {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        m = _BLOCK.search(n)
        g = f"block{int(m.group(1)):02d}" if m else ("emb" if "embeddings" in n else "head")
        if g not in lookup:
            lookup[g] = len(names)
            names.append(g)
        params.append(p)
        gidx.append(lookup[g])
    return params, gidx, names


@dataclass
class TrainResult:
    log: list = field(default_factory=list)
    seconds: float = 0.0
    peak_mem_mb: float | None = None
    steps: int = 0
    resumed_from: int | None = None   # step restored from a checkpoint, if any


def planned_steps(n_pairs: int, o: dict) -> int:
    """Optimiser steps a run will take (batches can shift by a pair, never in number)."""
    total = o["epochs"] * max(1, -(-n_pairs // o["batch_pairs"]))
    return min(total, o["max_steps"]) if o.get("max_steps") else total


def _bar(total: int, initial: int, desc: str | None):
    """Per-run progress bar with remaining time; silent when desc is None."""
    if desc is None:
        return None
    from tqdm.auto import tqdm
    return tqdm(total=total, initial=initial, desc=desc, unit="step", leave=False, dynamic_ncols=True)


class _Resume:
    """Restore / save the loop state through a Checkpointer (see acd.checkpoint)."""

    def __init__(self, ckpt, model, opt, sched, res, brng, prng):
        self.ckpt, self.model, self.opt, self.sched, self.res = ckpt, model, opt, sched, res
        self.brng, self.prng = brng, prng
        self.epoch, self.skip, self.elapsed = 0, 0, 0.0
        obj = ckpt.load() if ckpt is not None else None
        if obj is None:
            return
        CK.load_trainable_state(model, obj["model"])
        opt.load_state_dict(obj["opt"])
        if sched is not None and obj.get("sched") is not None:
            sched.load_state_dict(obj["sched"])
        res.log, res.steps, res.resumed_from = list(obj["log"]), int(obj["steps"]), int(obj["steps"])
        self.epoch, self.skip, self.elapsed = int(obj["epoch"]), int(obj["batch"]), float(obj["seconds"])
        brng.bit_generator.state = obj["brng_epoch"]
        if prng is not None and obj.get("prng") is not None:
            prng.bit_generator.state = obj["prng"]
        CK.set_rng_state(obj["rng"])
        print(f"resumed from checkpoint at step {res.steps} ({obj.get('saved_at', '')})")

    def maybe_save(self, epoch: int, batch_done: int, brng_epoch_state: dict, t0: float, final: bool = False):
        if self.ckpt is None or not (final or self.ckpt.due()):
            return
        self.ckpt.save({
            "model": CK.trainable_state(self.model), "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict() if self.sched is not None else None,
            "log": self.res.log, "steps": self.res.steps, "seconds": self.elapsed + time.time() - t0,
            "epoch": epoch, "batch": batch_done, "brng_epoch": brng_epoch_state,
            "prng": self.prng.bit_generator.state if self.prng is not None else None,
            "rng": CK.rng_state()})

def _optimizer(params, lr: float, wd: float):
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def _scheduler(opt, o: dict, n_pairs: int):
    """optim.scheduler: 'linear' = linear warm-up over warmup_ratio of the steps, then linear
    decay to 0 (BERT fine-tuning default); 'none' = constant LR. The step count is known in
    advance because the number of batches depends only on n_pairs and batch_pairs."""
    kind = o.get("scheduler", "none") or "none"
    if kind == "none":
        return None
    if kind != "linear":
        raise ValueError("optim.scheduler must be 'linear' or 'none'")
    total = o["epochs"] * max(1, -(-n_pairs // o["batch_pairs"]))
    if o.get("max_steps"):
        total = min(total, o["max_steps"])
    warm = int(o.get("warmup_ratio", 0.0) * total)

    def f(step):
        if step < warm:
            return (step + 1) / (warm + 1)
        return max(0.0, (total - step) / max(1, total - warm))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def train_teacher(model, enc: EncodedPairs, cfg: dict, seed: int, ckpt=None, on_step=None,
                  desc: str | None = None) -> TrainResult:
    """CE on both sides of every training pair (plan 4.1). ckpt: acd.checkpoint.Checkpointer for
    resuming after a disconnect; on_step: called after every step (overall progress bar)."""
    o = cfg["optim"]
    dev = device()
    model.to(dev).train()
    set_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = _optimizer(params, o["lr_teacher"], o["weight_decay"])
    sched = _scheduler(opt, o, len(enc.labels))
    brng = np.random.default_rng([seed, 0])
    res = TrainResult()
    rs = _Resume(ckpt, model, opt, sched, res, brng, None)
    bar = _bar(planned_steps(len(enc.labels), o), res.steps, desc)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for epoch in range(rs.epoch, o["epochs"]):
        bstate = brng.bit_generator.state
        for bi, idx in enumerate(make_batches(enc.labels, o["batch_pairs"], brng)):
            if epoch == rs.epoch and bi < rs.skip:
                continue   # done before the checkpoint
            if o.get("max_steps") and res.steps >= o["max_steps"]:
                break   # smoke mode only (plan phase A: two batches)
            z = model(**_batch_inputs(enc, idx, dev)).logits
            B = len(idx)
            y = torch.as_tensor(enc.labels[idx], device=dev)
            loss = L.ce_both(z[:B], z[B:], y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
            opt.step()
            if sched is not None:
                sched.step()
            res.steps += 1
            res.log.append({"step": res.steps, "epoch": epoch, "ce": float(loss.detach())})
            _tick(bar, on_step)
            rs.maybe_save(epoch, bi + 1, bstate, t0)
    if bar is not None:
        bar.close()
    res.seconds = rs.elapsed + time.time() - t0
    if dev.type == "cuda":
        res.peak_mem_mb = torch.cuda.max_memory_allocated() / 2**20
    return res


def train_student(model, enc: EncodedPairs, cfg: dict, seed: int, lam: float,
                  teacher_src: torch.Tensor | None = None, teacher_tgt: torch.Tensor | None = None,
                  ckpt=None, on_step=None, desc: str | None = None) -> TrainResult:
    """Train one student arm in place. teacher_* are cached logits aligned with enc (N x 2).
    ckpt / on_step / desc: resume after a disconnect, overall progress, per-run progress bar."""
    o, lo, arm = cfg["optim"], cfg["loss"], cfg
    use_teacher, use_pair = bool(arm["use_teacher"]), bool(arm["use_pair"])
    shuffle, direction = bool(arm.get("shuffle_pairs", False)), arm.get("direction", "plain")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    if use_teacher and teacher_src is None:
        raise ValueError("this arm needs cached teacher logits")
    if direction != "plain" and not (use_teacher and use_pair):
        raise ValueError("projection arms need both the teacher and the pair loss")
    beta, T, margin = lo["beta_kd"], lo["temperature_T"], lo["margin_m"]

    dev = device()
    model.to(dev).train()
    set_seed(seed)  # dropout stream identical across arms within a seed
    params = [p for p in model.parameters() if p.requires_grad]
    opt = _optimizer(params, o["lr_student"], o["weight_decay"])
    sched = _scheduler(opt, o, len(enc.labels))
    brng, prng = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])
    groups = parameter_groups(model) if direction != "plain" else None
    res = TrainResult()
    rs = _Resume(ckpt, model, opt, sched, res, brng, prng)
    bar = _bar(planned_steps(len(enc.labels), o), res.steps, desc)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for epoch in range(rs.epoch, o["epochs"]):
        bstate = brng.bit_generator.state
        for bi, idx in enumerate(make_batches(enc.labels, o["batch_pairs"], brng)):
            if epoch == rs.epoch and bi < rs.skip:
                continue   # done before the checkpoint
            if o.get("max_steps") and res.steps >= o["max_steps"]:
                break   # smoke mode only (plan phase A: two batches)
            B = len(idx)
            z = model(**_batch_inputs(enc, idx, dev)).logits
            zs, zt = z[:B], z[B:]
            y = torch.as_tensor(enc.labels[idx], device=dev)
            parts = {"ce": L.ce_both(zs, zt, y)}
            partner = None
            if use_pair:
                if shuffle or direction == "csgd_shuffled":
                    partner = torch.as_tensor(shuffled_partners(enc.labels[idx], enc.cluster_ids[idx], prng), device=dev)
                # direct pair loss: shuffled only for B_shuffle / D_shuffle
                parts["pair"] = L.pair_loss(zs, zt, y, margin, partner if shuffle else None)
            if use_teacher:
                ts, tt = teacher_src[idx].to(dev), teacher_tgt[idx].to(dev)
                parts["kd"] = L.kd_loss(zs, zt, ts, tt, T)
            row = {"step": res.steps + 1, "epoch": epoch, **{k: float(v.detach()) for k, v in parts.items()}}
            opt.zero_grad(set_to_none=True)
            if direction == "plain":
                loss = parts["ce"] + (beta * parts["kd"] if use_teacher else 0) + (lam * parts["pair"] if use_pair else 0)
                loss.backward()
            else:
                if direction == "csgd_shuffled":
                    parts["con2"] = L.pair_loss(zs, zt, y, margin, partner)
                elif direction == "csgd_ce_both":
                    parts["con2"] = parts["ce"]
                else:
                    parts["con2"] = parts["pair"]
                parts["src"] = L.ce_source(zs, y)
                row.update(_projected_step(parts, groups, lam, beta, direction))
            torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
            opt.step()
            if sched is not None:
                sched.step()
            res.steps += 1
            res.log.append(row)
            _tick(bar, on_step)
            rs.maybe_save(epoch, bi + 1, bstate, t0)
    if bar is not None:
        bar.close()
    res.seconds = rs.elapsed + time.time() - t0
    if dev.type == "cuda":
        res.peak_mem_mb = torch.cuda.max_memory_allocated() / 2**20
    return res


def _tick(bar, on_step) -> None:
    if bar is not None:
        bar.update(1)
    if on_step is not None:
        on_step()


def _projected_step(parts: dict, groups, lam: float, beta: float, direction: str) -> dict:
    """Write g_CE + lam*g_pair + beta*d into .grad, with d the (per-group) treated KD gradient.
    csgd*: d = g_KD + mu_src*g_src + mu_2*g_con2 (closest direction with no conflict).
    kd_norm_matched: d = g_KD * ||d*|| / ||g_KD|| (same direction, projected norm)."""
    params, gidx, names = groups
    keys = ["ce", "pair", "kd", "src", "con2"]
    uniq = []
    for k in keys:  # con2 may be the same tensor as ce or pair: differentiate once
        if not any(parts[k] is parts[u] for u in uniq):
            uniq.append(k)
    grads = {}
    for i, k in enumerate(uniq):
        g = torch.autograd.grad(parts[k], params, retain_graph=i < len(uniq) - 1, allow_unused=True)
        grads[k] = [torch.zeros_like(p) if gi is None else gi for gi, p in zip(g, params)]
    for k in keys:
        if k not in grads:
            grads[k] = grads[next(u for u in uniq if parts[u] is parts[k])]
    G = len(names)
    # per-group inner products of [src, con2] with each other and with kd
    Q = np.zeros((G, 2, 2))
    b = np.zeros((G, 2))
    kk = np.zeros(G)
    for pi, gi in enumerate(gidx):
        s, c, d = grads["src"][pi].reshape(-1), grads["con2"][pi].reshape(-1), grads["kd"][pi].reshape(-1)
        Q[gi] += np.array([[float(s @ s), float(s @ c)], [float(c @ s), float(c @ c)]])
        b[gi] += np.array([float(s @ d), float(c @ d)])
        kk[gi] += float(d @ d)
    proj = [project(Q[g], b[g], kk[g]) for g in range(G)]
    for pi, (p, gi) in enumerate(zip(params, gidx)):
        pr = proj[gi]
        if direction == "kd_norm_matched":
            d = grads["kd"][pi] * pr.ratio
        else:
            d = grads["kd"][pi] + float(pr.mu[0]) * grads["src"][pi] + float(pr.mu[1]) * grads["con2"][pi]
        p.grad = (grads["ce"][pi] + lam * grads["pair"][pi] + beta * d).detach()
    residual = min(float(np.min(b[g] + Q[g] @ proj[g].mu)) for g in range(G))
    return {"groups": G,
            "groups_in_conflict": sum(p.conflicts_before > 0 for p in proj),
            "constraints_violated": sum(p.conflicts_before for p in proj),
            "mean_norm_ratio": float(np.mean([p.ratio for p in proj])),
            "min_residual_after": residual}
