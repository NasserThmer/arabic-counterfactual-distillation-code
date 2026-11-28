"""Study 2 teacher targets and the four matched student objectives."""
from dataclasses import dataclass
import csv
import hashlib
import json
import math
import time
from pathlib import Path

ARMS = ("C", "D", "individual", "pairwise")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Teacher:
    seed: int
    nominal: int
    ids: list
    labels: list
    src: list
    tgt: list
    fingerprint: str


def load_teacher(root, nominal, seed, reader):
    """Load only the verified train cache matching the budget IDs and seed."""
    manifest = json.loads((root / "09_pairwise_correction/provenance/source_sha256.json").read_bytes())

    def verified(relative):
        path = root / relative
        if sha256(path) != manifest[relative]:
            raise ValueError(f"Source fingerprint mismatch: {relative}")
        return path

    ids = verified(f"02_data/processed/budget_{nominal}.txt").read_text().splitlines()
    base = f"04_outputs/cache/teacher/teacher_b{len(ids)}_s{seed}"
    meta = json.loads(verified(base + ".json").read_bytes())
    cache = verified(base + ".pt")
    raw = reader(cache)
    if (meta["seed"], meta["budget"]) != (seed, len(ids)) or ids != raw["pair_ids"] or len(ids) != len(set(ids)):
        raise ValueError("Mismatched teacher seed, budget or ordered IDs")
    labels = {}
    with verified("02_data/processed/pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train" and row["dataset"] == "maaks":
                y, t = int(row["source_label"]), int(row["target_label"])
                if {y, t} != {0, 1} or row["pair_id"] in labels:
                    raise ValueError("Non-complementary labels or duplicate training ID")
                labels[row["pair_id"]] = y
    sides = []
    for key in ("src", "tgt"):
        rows = raw[key].tolist() if hasattr(raw[key], "tolist") else raw[key]
        if len(rows) != len(ids) or any(len(r) != 2 or not all(map(math.isfinite, r)) for r in rows):
            raise ValueError("Invalid binary logits")
        sides.append(rows)
    return Teacher(seed, nominal, ids, [labels[i] for i in ids], *sides, manifest[base + ".pt"])


def targets(src, tgt, y, arm, margin):
    """Return source logits, target logits and the pair's binary KD weight."""
    if arm not in ARMS or y not in (0, 1):
        raise ValueError("Unknown arm or source polarity")
    if arm in ("C", "D"):
        return src, tgt, True
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("Correction requires a positive finite per-text margin")
    a, b = src[1] - src[0], tgt[1] - tgt[0]
    p, n = (a, b) if y else (b, a)
    low, high = margin - p, -margin - n
    if low > high:
        return src, tgt, False
    shift = max(low, min(0.0, high))
    if shift == 0:
        return src, tgt, True
    dp, dn = (shift, shift) if arm == "pairwise" else (max(0.0, low), min(0.0, high))
    ds, dt = (dp, dn) if y else (dn, dp)
    # Move the score by delta while preserving each text's logit midpoint.
    return (src[0] - ds / 2, src[1] + ds / 2), (tgt[0] - dt / 2, tgt[1] + dt / 2), True


def tensor_targets(teacher, arm, margin):
    import torch
    rows = [targets(s, t, y, arm, margin)
            for s, t, y in zip(teacher.src, teacher.tgt, teacher.labels, strict=True)]
    src, tgt, mask = zip(*rows)
    return torch.tensor(src, dtype=torch.float32), torch.tensor(tgt, dtype=torch.float32), torch.tensor(mask)


def batch_objective(zs, zt, y, teacher_batch, arm, loss_cfg, lambda_d):
    """CE on every pair. Average masked KD over the original batch size."""
    from acd import losses as L
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    ts, tt, eligible = teacher_batch
    if eligible.shape != y.shape or len(y) == 0:
        raise ValueError("Expected one eligibility flag per pair")
    temperature = loss_cfg["temperature_T"]
    ce = L.ce_both(zs, zt, y)
    if arm in ("C", "D") or eligible.all():
        kd = L.kd_loss(zs, zt, ts, tt, temperature)
    elif eligible.any():
        kd = L.kd_loss(zs[eligible], zt[eligible], ts[eligible], tt[eligible], temperature)
        kd = kd * (eligible.sum() / len(y))
    else:
        kd = zs[:0].sum() + zt[:0].sum()
    total = ce + loss_cfg["beta_kd"] * kd
    parts = {"ce": ce, "kd": kd}
    if arm == "D":
        parts["pair"] = L.pair_loss(zs, zt, y, loss_cfg["margin_m"])
        total = total + lambda_d * parts["pair"]
    return total, parts


def train_arm(enc, teacher, arm, margin, cfg, lambda_d, *, model_factory=None, resume=True, desc=None):
    """Train a fresh student from the seed-matched cache. Return model and training log.

    The caller persists the completed model/results before clearing the returned checkpointer.
    One worker owns each arm/seed/budget/configuration checkpoint.
    """
    import numpy as np
    import torch
    from acd import train as tr, checkpoint as ck
    from acd.runs import code_fingerprint
    if list(enc.pair_ids) != teacher.ids or list(enc.labels) != teacher.labels:
        raise ValueError("Teacher IDs or polarities are misaligned with the student")
    if model_factory is None:
        from acd.models import build_student
        model_factory = build_student
    seed = teacher.seed
    tr.set_seed(seed)
    model = model_factory(cfg, seed)
    dev = tr.device()
    model.to(dev).train()
    tr.set_seed(seed)
    cached = tensor_targets(teacher, arm, margin)
    o = cfg["optim"]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = tr._optimizer(params, o["lr_student"], o["weight_decay"])
    sched = tr._scheduler(opt, o, len(teacher.ids))
    rng = np.random.default_rng([seed, 0])
    result = tr.TrainResult()
    cp = None
    if resume:
        fp = ck.fingerprint(arm, margin, lambda_d, teacher.seed, teacher.fingerprint, teacher.ids,
                            cfg, code_fingerprint(), sha256(Path(__file__)))
        cp = ck.Checkpointer("study2_" + fp, fp, cfg["runtime"]["checkpoint_minutes"])
    state = tr._Resume(cp, model, opt, sched, result, rng, None)
    bar = tr._bar(tr.planned_steps(len(teacher.ids), o), result.steps, desc)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for epoch in range(state.epoch, o["epochs"]):
        epoch_state = rng.bit_generator.state
        for bi, idx in enumerate(tr.make_batches(enc.labels, o["batch_pairs"], rng)):
            if epoch == state.epoch and bi < state.skip:
                continue
            if o.get("max_steps") and result.steps >= o["max_steps"]:
                break
            z = model(**tr._batch_inputs(enc, idx, dev)).logits
            zs, zt = z.split(len(idx))
            y = torch.as_tensor(enc.labels[idx], device=dev)
            teacher_batch = tuple(t[idx].to(dev) for t in cached)
            total, parts = batch_objective(zs, zt, y, teacher_batch, arm, cfg["loss"], lambda_d)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
            opt.step()
            if sched is not None:
                sched.step()
            result.steps += 1
            result.log.append(dict(step=result.steps, epoch=epoch, eligible=int(teacher_batch[2].sum()),
                                   **{k: float(v.detach()) for k, v in parts.items()}))
            tr._tick(bar, None)
            state.maybe_save(epoch, bi + 1, epoch_state, start)
    if bar is not None:
        bar.close()
    result.seconds = state.elapsed + time.time() - start
    if dev.type == "cuda":
        result.peak_mem_mb = torch.cuda.max_memory_allocated() / 2**20
    return model, result, cp
