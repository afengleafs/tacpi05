"""Attentive pooling for compressing per-sensor Sparsh patch tokens.

Sparsh-MAE emits 196 patch tokens per sensor (14×14 grid at 224²). Feeding all
196 × S into the joint-attention backbone bloats the prefix quadratically. This
module distills each sensor's 196 patches down to ``num_queries`` summary tokens
via cross-attention with learned queries — the same pattern recommended by the
Sparsh-skin downstream head.

Same weights apply independently per sensor; sensor identity is preserved by
keeping the per-sensor outputs adjacent in the token sequence and relying on
RoPE positions downstream.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentivePool(nn.Module):
    """K learned queries cross-attend to (B, N, D) → (B, K, D)."""

    def __init__(self, dim: int = 768, num_queries: int = 32, num_heads: int = 8):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln_kv = nn.LayerNorm(dim)
        self.ln_q = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, N, D) -> (B, K, D)
        B = x.shape[0]
        q = self.ln_q(self.queries).expand(B, -1, -1)
        k = self.ln_kv(x)
        out, _ = self.attn(q, k, k, need_weights=False)
        return out


__all__ = ["AttentivePool"]
