"""Projection of the KD gradient onto {v : v.g_src >= 0, v.g_pair >= 0}, per parameter group.

Works on inner products only: Q = G^T G (k x k), b = G^T g_KD, kk = ||g_KD||^2, so nothing of
size d x k is materialised.  Primal: d* = argmin_v 0.5||v - g_KD||^2 s.t. G^T v >= 0.
Dual: mu* = argmin_{mu>=0} 0.5 mu^T Q mu + mu^T b and d* = g_KD + G mu*  (GEM geometry,
Lopez-Paz & Ranzato 2017). Exact for k <= 3 by enumerating active sets.
Adapted from the tested solver of the CSGD project (D:/Research/CSGD-Counterfactual-Distillation).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


def solve_dual(Q, b, eps: float = 1e-10) -> np.ndarray:
    Q = np.asarray(Q, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    k = b.shape[0]
    if np.all(b >= 0):
        return np.zeros(k)
    ridge = eps * max(float(np.max(np.abs(np.diag(Q)))), 1e-30)
    best_val, best_mu = None, None
    for r in range(1, k + 1):
        for S in itertools.combinations(range(k), r):
            S = list(S)
            mu = np.zeros(k)
            try:
                mu[S] = np.linalg.solve(Q[np.ix_(S, S)] + ridge * np.eye(r), -b[S])
            except np.linalg.LinAlgError:
                continue
            if np.any(mu < -1e-12 * (1 + np.abs(mu).max())):
                continue
            mu = np.maximum(mu, 0.0)
            grad = Q @ mu + b
            tol = 1e-8 * (1 + np.abs(b).max() + np.abs(Q).max() * (1 + mu.max()))
            if np.all(grad >= -tol):
                val = 0.5 * mu @ Q @ mu + mu @ b
                if best_val is None or val < best_val:
                    best_val, best_mu = val, mu
    if best_mu is None:
        best_mu = _pgd_dual(Q + ridge * np.eye(k), b)
    return best_mu


def _pgd_dual(Q, b, iters: int = 5000) -> np.ndarray:
    L = max(np.linalg.eigvalsh(Q).max(), 1e-30)
    mu = np.zeros_like(b)
    for _ in range(iters):
        mu = np.maximum(mu - (Q @ mu + b) / L, 0.0)
    return mu


@dataclass
class Projection:
    mu: np.ndarray        # coefficients on the constraint gradients (zeros if no conflict)
    ratio: float          # ||d*|| / ||g_KD||
    conflicts_before: int # number of violated constraints (b_c < 0)
    corrected: bool


def project(Q, b, kk: float) -> Projection:
    b = np.asarray(b, dtype=np.float64)
    viol = int((b < 0).sum())
    if viol == 0:
        return Projection(np.zeros_like(b), 1.0, 0, False)
    mu = solve_dual(Q, b)
    ns2 = max(kk + 2.0 * mu @ b + mu @ np.asarray(Q) @ mu, 0.0)   # ||g_KD + G mu||^2
    nk = float(np.sqrt(max(kk, 0.0)))
    return Projection(mu, float(np.sqrt(ns2)) / nk if nk > 0 else 0.0, viol, True)


def project_dense(g_kd: np.ndarray, G: np.ndarray):
    """Reference dense projection used by the tests: returns d*, mu."""
    mu = solve_dual(G.T @ G, G.T @ g_kd)
    return g_kd + G @ mu, mu
