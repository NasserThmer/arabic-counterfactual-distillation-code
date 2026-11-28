"""From run folders to the numbers, tables and figures of the paper (plan sections 5-7).

collect()            -> metrics_by_seed.csv   (one row per run x evaluated split)
select_lambda()      -> shared lambda* for B and D (plan, phase B step 2)
csgd_gate()          -> include CSGD in the test phase or not (plan, phase B step 4)
contrasts()          -> contrast_intervals.csv (paired bootstrap over seeds and clusters)
training_cost()      -> training_cost.csv
latex_main_table(), plot_contrasts(), plot_budget_curve()
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import paths

PRIMARY = {"B-A": ("B", "A"), "D-C": ("D", "C")}
ARM_ORDER = ["A", "B", "C", "D", "B_shuffle", "D_shuffle", "CSGD", "CSGD_shuffled", "CSGD_ce_both", "KD_norm_matched"]


# ------------------------------------------------------------------ collection
def run_dirs(stage: str, root: Path | None = None):
    base = (root or paths.OUTPUTS) / stage
    for d in sorted(base.iterdir()) if base.exists() else []:
        m = d / "metrics.json"
        if m.exists() and json.loads(m.read_text(encoding="utf-8")).get("status") == "done":
            yield d


def collect(stage: str, root: Path | None = None, save: bool = True) -> pd.DataFrame:
    rows = []
    for d in run_dirs(stage, root):
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        for split, vals in m.items():
            if split == "status":
                continue
            rows.append({"run": d.name, "arm": c["arm"], "budget": c["budget"], "seed": c["seed"],
                         "lambda": c.get("lambda", 0.0), "split": split, **vals})
    df = pd.DataFrame(rows)
    if save and len(df):
        paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
        df.to_csv(paths.ANALYSIS / f"metrics_by_seed_{stage}.csv", index=False)
    return df


def training_cost(stage: str, root: Path | None = None, save: bool = True) -> pd.DataFrame:
    rows = []
    for d in run_dirs(stage, root):
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        k = json.loads((d / "cost.json").read_text(encoding="utf-8"))
        env = json.loads((d / "env.json").read_text(encoding="utf-8"))
        rows.append({"arm": c["arm"], "budget": c["budget"], "seed": c["seed"], "lambda": c.get("lambda", 0.0),
                     "train_seconds": k["train_seconds"], "peak_mem_mb": k["peak_mem_mb"],
                     "params_total": k["params"]["total"], "gpu": env.get("gpu")})
    df = pd.DataFrame(rows)
    if save and len(df):
        df.to_csv(paths.ANALYSIS / f"training_cost_{stage}.csv", index=False)
    return df


# ------------------------------------------------------------------ development decisions
def select_lambda(dev: pd.DataFrame, budget: int, tolerance: float = 0.10) -> tuple[float, pd.DataFrame]:
    """Smallest positive lambda whose mean dev Macro-F1 over B and D (and seeds) is within
    `tolerance` points of the best positive lambda. Returns (lambda*, table of all weights)."""
    d = dev[(dev.split == "dev") & (dev.budget == budget)]
    zero = d[d.arm.isin(["A", "C"])].assign(arm=d.arm.map({"A": "B", "C": "D"}), **{"lambda": 0.0})
    d = pd.concat([d[d.arm.isin(["B", "D"])], zero])
    table = d.groupby(["lambda", "arm"]).macro_f1.mean().unstack()
    table["mean_B_D"] = table[["B", "D"]].mean(axis=1)
    pos = table[table.index > 0]
    best = pos.mean_B_D.max()
    lam = float(min(l for l, v in pos.mean_B_D.items() if v >= best - tolerance))
    return lam, table


def csgd_gate(dev: pd.DataFrame, budget: int, lam: float) -> dict:
    """Plan phase B step 4: >= +1.00 Macro-F1 over D on average, positive in >= 4 of 5 seeds,
    and a positive mean difference against KD_norm_matched and CSGD_shuffled."""
    d = dev[(dev.split == "dev") & (dev.budget == budget) & (np.isclose(dev["lambda"], lam))]
    piv = d.pivot_table(index="seed", columns="arm", values="macro_f1")
    need = ["CSGD", "D", "KD_norm_matched", "CSGD_shuffled"]
    missing = [a for a in need if a not in piv]
    if missing:
        return {"include": False, "reason": f"missing arms {missing}"}
    diff = piv["CSGD"] - piv["D"]
    res = {"mean_gain_vs_D": float(diff.mean()), "seeds_positive": int((diff > 0).sum()), "n_seeds": int(diff.size),
           "mean_vs_norm_matched": float((piv["CSGD"] - piv["KD_norm_matched"]).mean()),
           "mean_vs_shuffled": float((piv["CSGD"] - piv["CSGD_shuffled"]).mean())}
    res["include"] = bool(res["mean_gain_vs_D"] >= 1.0 and res["seeds_positive"] >= 4
                          and res["mean_vs_norm_matched"] > 0 and res["mean_vs_shuffled"] > 0)
    return res


# ------------------------------------------------------------------ paired bootstrap
def _stats_cube(stage: str, arms, budget: int, split: str, lam_by_arm: dict, root=None):
    """stats[arm] -> array (n_seeds, n_clusters, k) of per-cluster sufficient statistics."""
    preds = {}
    for d in run_dirs(stage, root):
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        a = c["arm"]
        if a in arms and c["budget"] == budget and np.isclose(c.get("lambda", 0.0), lam_by_arm.get(a, 0.0)):
            p = pd.read_csv(d / "predictions.csv", dtype={"item_id": str, "cluster_id": str})
            preds[(a, c["seed"])] = p[p.split == split]
    seeds = sorted({s for (_, s) in preds})
    missing = [(a, s) for a in arms for s in seeds if (a, s) not in preds]
    if missing:
        raise ValueError(f"missing runs: {missing}")
    clusters = sorted(set().union(*[set(p.cluster_id) for p in preds.values()]))
    cube, cols = {}, None
    for a in arms:
        mats = []
        for s in seeds:
            st = M.cluster_stats(preds[(a, s)]).reindex(clusters).fillna(0.0)
            cols = list(st.columns)
            mats.append(st.to_numpy())
        cube[a] = np.stack(mats)
    return cube, seeds, clusters, cols


def _metric(agg: np.ndarray, cols: list[str], metric: str) -> np.ndarray:
    ix = {c: i for i, c in enumerate(cols)}
    if metric == "macro_f1":
        return 100 * M.macro_f1_from_counts(*(agg[..., ix[c]] for c in ("tp1", "fp1", "fn1", "tp0", "fp0", "fn0")))
    num = {"both_correct": "both", "rank_accuracy": "rank"}[metric]
    return 100 * agg[..., ix[num]] / np.maximum(agg[..., ix["pairs"]], 1)


def contrast(stage: str, budget: int, split: str, plus, minus, metric: str = "macro_f1",
             lam_by_arm: dict | None = None, n_boot: int = 10_000, seed: int = 2027,
             levels=(95.0, 98.33), root=None) -> dict:
    """Difference sum(plus) - sum(minus) of per-seed metrics, averaged over seeds.
    plus/minus are lists of arms, e.g. interaction: plus=[D, A], minus=[C, B].
    Bootstrap: seeds and test clusters resampled together, same draws for every arm (Owen 2007)."""
    lam_by_arm = lam_by_arm or {}
    arms = list(dict.fromkeys(list(plus) + list(minus)))
    cube, seeds, clusters, cols = _stats_cube(stage, arms, budget, split, lam_by_arm, root)
    sign = {a: 0 for a in arms}
    for a in plus:
        sign[a] += 1
    for a in minus:
        sign[a] -= 1

    def diff(ws, wc):
        tot = 0.0
        for a in arms:
            if sign[a]:
                agg = np.einsum("c,sck->sk", wc, cube[a])          # per seed
                per_seed = _metric(agg, cols, metric)
                tot = tot + sign[a] * per_seed
        return tot

    ones_s, ones_c = np.ones(len(seeds)), np.ones(len(clusters))
    per_seed = diff(ones_s, ones_c)
    est = float(per_seed.mean())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        ws = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)))
        wc = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters))).astype(float)
        boots[i] = float((ws * diff(ws, wc)).sum() / ws.sum())
    out = {"metric": metric, "split": split, "budget": budget, "estimate": est,
           "per_seed": ";".join(f"{v:.2f}" for v in per_seed), "n_seeds": len(seeds), "n_clusters": len(clusters)}
    for lv in levels:
        a = (100 - lv) / 2
        out[f"lo_{lv:g}"], out[f"hi_{lv:g}"] = (float(np.percentile(boots, a)), float(np.percentile(boots, 100 - a)))
    return out


def primary_contrasts(stage: str, budget: int, split: str, lam: float, metric: str = "macro_f1", **kw) -> pd.DataFrame:
    lab = {"A": 0.0, "C": 0.0, "B": lam, "D": lam}
    rows = [
        {"contrast": "B-A", **contrast(stage, budget, split, ["B"], ["A"], metric, lab, **kw)},
        {"contrast": "D-C", **contrast(stage, budget, split, ["D"], ["C"], metric, lab, **kw)},
        {"contrast": "(D-C)-(B-A)", **contrast(stage, budget, split, ["D", "A"], ["C", "B"], metric, lab, **kw)},
    ]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tables and figures
def latex_main_table(metrics: pd.DataFrame, lam: float, metric: str = "macro_f1", out: Path | None = None) -> str:
    """Mean (SD) over seeds by test split x budget x arm A-D -> 07_manuscript/tables/main_results.tex."""
    m = metrics[(metrics.arm.isin(["A", "C"])) | (np.isclose(metrics["lambda"], lam) & metrics.arm.isin(["B", "D"]))]
    g = m.groupby(["split", "budget", "arm"])[metric].agg(["mean", "std"]).reset_index()
    lines = [r"\begin{tabularx}{\textwidth}{llCCCC}", r"\toprule",
             r"\textbf{Test} & \textbf{Budget} & \textbf{A: SFT} & \textbf{B: SFT+pair} & \textbf{C: KD} & \textbf{D: KD+pair}\\",
             r"\midrule"]
    names = {"dev": "MSA dev", "test_msa": "MSA", "test_dialect": "Dialect"}
    for (split, budget), grp in g.groupby(["split", "budget"]):
        cells = []
        for a in "ABCD":
            r = grp[grp.arm == a]
            cells.append("--" if r.empty else f"{r['mean'].iloc[0]:.2f} ({r['std'].iloc[0]:.2f})")
        lines.append(f"{names.get(split, split)} & {budget} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    tex = "\n".join(lines) + "\n"
    out = out or (paths.MANUSCRIPT / "tables" / "main_results.tex")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex, encoding="utf-8")
    return tex


def plot_contrasts(table: pd.DataFrame, out: Path, title: str = "", level: str = "95") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics_ = list(dict.fromkeys(table.metric))
    fig, axes = plt.subplots(1, len(metrics_), figsize=(5 * len(metrics_), 0.6 * table.contrast.nunique() + 1.5),
                             sharey=True, squeeze=False)
    labels = {"macro_f1": "Macro-F1", "both_correct": "Both labels correct", "rank_accuracy": "Ranking accuracy"}
    for ax, met in zip(axes[0], metrics_):
        t = table[table.metric == met].reset_index(drop=True)
        y = np.arange(len(t))[::-1]
        ax.errorbar(t.estimate, y, xerr=[t.estimate - t[f"lo_{level}"], t[f"hi_{level}"] - t.estimate],
                    fmt="o", color="#1f5f8b", capsize=3)
        ax.axvline(0, color="grey", ls="--", lw=1)
        ax.set_yticks(y, t.contrast)
        ax.set_title(labels.get(met, met))
        ax.set_xlabel("Difference (percentage points)")
        ax.grid(axis="x", alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def plot_budget_curve(rows: pd.DataFrame, out: Path, level: str = "95") -> None:
    """rows: contrast table with columns contrast (B-A / D-C), budget, split, estimate, lo_, hi_."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    splits = list(dict.fromkeys(rows.split))
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 3.5), squeeze=False)
    for ax, sp in zip(axes[0], splits):
        for (name, grp), col in zip(rows[rows.split == sp].groupby("contrast"), ["#b5523b", "#1f5f8b"]):
            grp = grp.sort_values("budget")
            ax.errorbar(grp.budget, grp.estimate, yerr=[grp.estimate - grp[f"lo_{level}"], grp[f"hi_{level}"] - grp.estimate],
                        fmt="o-", capsize=3, label=name, color=col)
        ax.axhline(0, color="grey", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("Training pairs")
        ax.set_ylabel("Macro-F1 difference (points)")
        ax.set_title(sp)
        ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ full tables for the paper
SECONDARY = {"B-B_shuffle": (["B"], ["B_shuffle"]), "D-D_shuffle": (["D"], ["D_shuffle"]),
             "CSGD-D": (["CSGD"], ["D"]), "CSGD-KD_norm_matched": (["CSGD"], ["KD_norm_matched"]),
             "CSGD-CSGD_shuffled": (["CSGD"], ["CSGD_shuffled"]), "CSGD-CSGD_ce_both": (["CSGD"], ["CSGD_ce_both"])}


def contrast_table(stage: str, budgets, splits, lam: float, metrics=("macro_f1", "both_correct", "rank_accuracy"),
                   secondary_budget: int | None = None, save: bool = True, **kw) -> pd.DataFrame:
    """Primary contrasts for every budget x split x metric, plus the shuffle / CSGD contrasts at
    secondary_budget when those runs exist -> 05_analysis/contrast_intervals_<stage>.csv."""
    rows = []
    for b in budgets:
        for sp in splits:
            for met in metrics:
                if met != "macro_f1" and sp.startswith("single_"):
                    continue
                t = primary_contrasts(stage, b, sp, lam, met, **kw)
                rows += t.assign(family="primary").to_dict("records")
                if b == secondary_budget:
                    for name, (plus, minus) in SECONDARY.items():
                        lab = {a: lam for a in plus + minus}
                        try:
                            r = contrast(stage, b, sp, plus, minus, met, lab, **kw)
                        except (ValueError, KeyError):
                            continue          # arm not run (e.g. CSGD not included)
                        rows.append({"contrast": name, **r, "family": "secondary"})
    df = pd.DataFrame(rows)
    if save and len(df):
        paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
        df.to_csv(paths.ANALYSIS / f"contrast_intervals_{stage}.csv", index=False)
    return df


def error_table(stage: str, budget: int, split: str, lam: float, arms=("A", "B", "C", "D"), root=None,
                save: bool = True) -> pd.DataFrame:
    """One row per test pair: number of seeds in which each arm gets both sides right, with the
    texts joined back from pairs.csv -> 05_analysis/error_analysis_<split>_b<budget>.csv."""
    from . import data as D
    lab = {a: (0.0 if a in ("A", "C") else lam) for a in arms}
    counts = {}
    for d in run_dirs(stage, root):
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        a = c["arm"]
        if a in arms and c["budget"] == budget and np.isclose(c.get("lambda", 0.0), lab[a]):
            p = pd.read_csv(d / "predictions.csv", dtype={"item_id": str, "cluster_id": str})
            pv = M.pair_view(p[p.split == split])
            counts[a] = counts.get(a, 0) + pv.both_correct.astype(int)
    if not counts:
        return pd.DataFrame()
    t = pd.DataFrame({f"both_correct_seeds_{a}": v for a, v in counts.items()})
    pairs = D.load_pairs().set_index("pair_id")
    keep = [c for c in ("cluster_id", "source_text", "target_text", "source_label", "edit_rule", "dialect") if c in pairs]
    t = t.join(pairs[keep])
    if {"both_correct_seeds_D", "both_correct_seeds_C"} <= set(t):
        t["D_minus_C"] = t.both_correct_seeds_D - t.both_correct_seeds_C
    if {"both_correct_seeds_B", "both_correct_seeds_A"} <= set(t):
        t["B_minus_A"] = t.both_correct_seeds_B - t.both_correct_seeds_A
    t = t.reset_index(names="pair_id")
    if save:
        paths.ANALYSIS.mkdir(parents=True, exist_ok=True)
        t.to_csv(paths.ANALYSIS / f"error_analysis_{split}_b{budget}.csv", index=False, encoding="utf-8")
    return t
