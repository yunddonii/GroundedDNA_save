"""Visual / text adapters placed on top of frozen SigLIP2 outputs.

VisualAdapter and TextAdapter are SEPARATE nn.Module instances. They never
share parameters — instantiate one for the visual branch and another for the
text branch. Each adapter is a small MLP:

    LayerNorm -> Linear -> GELU -> Dropout -> Linear  (+ optional residual)

This is the only place where trainable parameters live when the SigLIP2
backbone is frozen (which is the default).
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn


class _MLPAdapter(nn.Module):
    """Internal block used to build VisualAdapter and TextAdapter.

    Two SEPARATE instances are created (one per branch). Parameters are NEVER
    shared between instances.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        residual: bool = True,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or out_dim
        self.in_dim  = int(in_dim)
        self.out_dim = int(out_dim)

        self.norm = nn.LayerNorm(in_dim)
        self.fc1  = nn.Linear(in_dim, hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2  = nn.Linear(hidden_dim, out_dim)

        # residual is only valid when the input/output dims match
        self.residual = bool(residual and (in_dim == out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., in_dim]
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)                 # [..., out_dim]
        if self.residual:
            h = h + x
        return h


class VisualAdapter(_MLPAdapter):
    """Adapter for visual tokens.

    Expected input shape:  [B, N, in_dim]   (N = number of patch tokens, no [CLS])
    Output shape:          [B, N, out_dim]
    """
    pass


class TextAdapter(_MLPAdapter):
    """Adapter for per-part text features.

    Expected input shape:  [B, M, in_dim]   (M = number of structured parts)
    Output shape:          [B, M, out_dim]
    """
    pass


# =====================================================================
# Linear adapter (v30 ablation, 2026-05-15)
# =====================================================================
# Single-Linear projection (LayerNorm -> Linear, no GELU, no hidden), so
# the only trainable params are the in_dim*out_dim weight + bias + the
# affine LayerNorm. Used to test whether the 2-layer MLP capacity in
# `_MLPAdapter` is actually needed: with only 30K params CIBHash hits
# mAP 0.6543 on Flickr25k using a flat Linear(768, 36); we want to see
# how a comparable minimal projection behaves inside our compositional
# pipeline.

class _LinearAdapter(nn.Module):
    """LayerNorm + single Linear projection (no MLP).

    Forward:
        x [..., in_dim]  ->  LayerNorm  ->  Linear  ->  (+ x if in==out and residual=True)
        ->  [..., out_dim]

    Params: in_dim * (out_dim + 1) + 2 * in_dim   (LN gamma/beta).
    For 768 -> 768 this is ~0.59M (vs ~2.36M for the 2-layer MLP).
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim  = int(in_dim)
        self.out_dim = int(out_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.fc   = nn.Linear(in_dim, out_dim)
        self.residual = bool(residual and (in_dim == out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc(h)
        if self.residual:
            h = h + x
        return h


class VisualLinearAdapter(_LinearAdapter):
    pass


class TextLinearAdapter(_LinearAdapter):
    pass


# =====================================================================
# CLIP-Adapter-style text adapter (2026-10-21, text-path addendum R)
# =====================================================================
# Gao et al., "CLIP-Adapter: Better Vision-Language Models with Feature Adapters" (arXiv 2110.04544): a small bottleneck MLP whose output is
# MIXED with the frozen CLIP feature by a fixed residual ratio alpha, so the adapted feature stays close to CLIP's aligned space. Our text
# features (512-d, CLIP text projection space) must reach d_model (768), so the mixed feature goes through ONE linear map shared by every
# slot; per-slot freedom is only the small residual bottleneck.
class ClipStyleTextAdapter(nn.Module):
    """y = P((1 - alpha) * x + alpha * A(x)),  A = Linear(in, b) -> GELU -> Linear(b, in),  P = shared Linear(in, out).

    A's second layer is zero-initialised, so at step 0 every slot maps its caption vector through the same linear P."""

    def __init__(self, in_dim: int, out_dim: int, bottleneck: int, alpha: float, shared_proj: nn.Linear) -> None:
        super().__init__()
        if not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"ClipStyleTextAdapter: alpha must be in (0, 1], got {alpha}")
        if int(bottleneck) < 1:
            raise ValueError(f"ClipStyleTextAdapter: bottleneck must be >= 1, got {bottleneck}")
        if shared_proj.in_features != int(in_dim) or shared_proj.out_features != int(out_dim):
            raise ValueError("ClipStyleTextAdapter: shared projection has the wrong shape")
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        self.alpha = float(alpha)
        self.down = nn.Linear(in_dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, in_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.proj = shared_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = (1.0 - self.alpha) * x + self.alpha * self.up(self.act(self.down(x)))
        return self.proj(h)


def build_clip_style_text_adapters(n_slots: int, in_dim: int, out_dim: int, bottleneck: int, alpha: float,
                                   shared: bool = True) -> nn.ModuleList:
    """One ClipStyleTextAdapter per slot. shared=True (addendum R): every slot holds the SAME projection module;
    shared=False (2026-10-21, addendum R2): every slot gets its own projection P_m (built right before its bottleneck)."""
    if shared:
        proj = nn.Linear(in_dim, out_dim)
        return nn.ModuleList([ClipStyleTextAdapter(in_dim, out_dim, bottleneck, alpha, proj) for _ in range(int(n_slots))])
    return nn.ModuleList([ClipStyleTextAdapter(in_dim, out_dim, bottleneck, alpha, nn.Linear(in_dim, out_dim)) for _ in range(int(n_slots))])
