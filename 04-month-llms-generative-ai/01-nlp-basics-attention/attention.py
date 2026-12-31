"""Scaled dot-product and multi-head attention (boolean mask: True means keep)."""
from __future__ import annotations
import math
import torch
from torch import nn


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (context, attention_weights).

    Shapes: Q (..., Lq, D), K (..., Lk, D), V (..., Lk, Dv).
    A boolean mask must broadcast to (..., Lq, Lk); True = allowed.
    """
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key dimensions must match")
    if key.shape[-2] != value.shape[-2]:
        raise ValueError("key and value sequence lengths must match")
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    weights = torch.softmax(scores, dim=-1)
    if dropout_p:
        weights = torch.nn.functional.dropout(weights, p=dropout_p, training=training)
    return weights @ value, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if hidden_size <= 0 or num_heads <= 0 or hidden_size % num_heads:
            raise ValueError("hidden_size must be positive and divisible by num_heads")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias)
        self.dropout = dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor | None = None,
                mask: torch.Tensor | None = None, causal: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if query.ndim != 3:
            raise ValueError("query must have shape (batch, sequence, hidden)")
        key_value = query if key_value is None else key_value
        q = self._split(self.q_proj(query))
        k = self._split(self.k_proj(key_value))
        v = self._split(self.v_proj(key_value))
        if causal:
            q_len, k_len = q.shape[-2], k.shape[-2]
            causal_mask = torch.ones((q_len, k_len), dtype=torch.bool, device=q.device).tril(diagonal=k_len - q_len)
            mask = causal_mask if mask is None else (mask & causal_mask)
        context, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout, self.training)
        context = context.transpose(1, 2).contiguous().view(query.shape[0], query.shape[1], self.hidden_size)
        return self.out_proj(context), weights


if __name__ == "__main__":
    x = torch.randn(2, 6, 32)
    layer = MultiHeadAttention(32, 4)
    y, weights = layer(x, causal=True)
    print("output:", tuple(y.shape), "attention:", tuple(weights.shape))
