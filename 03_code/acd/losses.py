"""Losses of plan section 4.2. Logits have shape (B, 2): column 1 = positive, column 0 = negative."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def polarity_score(logits: torch.Tensor) -> torch.Tensor:
    """s(x) = z_+(x) - z_-(x)."""
    return logits[:, 1] - logits[:, 0]


def ce_both(z_src: torch.Tensor, z_tgt: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(1/2N) sum_i [CE(z_i, y_i) + CE(z'_i, 1 - y_i)]."""
    return 0.5 * (F.cross_entropy(z_src, y) + F.cross_entropy(z_tgt, 1 - y))


def ce_source(z_src: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """CE on the original side only: the first CSGD constraint."""
    return F.cross_entropy(z_src, y)


def pair_loss(z_src: torch.Tensor, z_tgt: torch.Tensor, y: torch.Tensor, margin: float,
              partner: torch.Tensor | None = None) -> torch.Tensor:
    """(1/N) sum_i softplus(m - (2 y_i - 1) [s(x_i) - s(x'_{p(i)})]).
    partner = None uses the true pairing; otherwise target p(i) is compared with source i
    (shuffled-partner control: same forward pass, targets re-indexed)."""
    s_src = polarity_score(z_src)
    s_tgt = polarity_score(z_tgt)
    if partner is not None:
        s_tgt = s_tgt[partner]
    sign = 2.0 * y.float() - 1.0
    return F.softplus(margin - sign * (s_src - s_tgt)).mean()


def kd_loss(z_src: torch.Tensor, z_tgt: torch.Tensor, t_src: torch.Tensor, t_tgt: torch.Tensor,
            T: float) -> torch.Tensor:
    """(T^2 / 2N) sum_j KL(p_T^(j) || p_S^(j)) over both sides of every pair."""
    zs = torch.cat([z_src, z_tgt])
    zt = torch.cat([t_src, t_tgt]).to(zs.dtype)
    log_ps = F.log_softmax(zs / T, dim=-1)
    log_pt = F.log_softmax(zt / T, dim=-1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1)
    return (T * T) * kl.mean()
