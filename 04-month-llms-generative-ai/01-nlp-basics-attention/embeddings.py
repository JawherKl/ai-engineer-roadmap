"""Embedding lookup and sinusoidal position encodings."""
from __future__ import annotations
import math
import torch
from torch import nn


def sinusoidal_position_encoding(max_length: int, hidden_size: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    if max_length < 0 or hidden_size <= 0:
        raise ValueError("max_length must be >= 0 and hidden_size must be > 0")
    positions = torch.arange(max_length, device=device, dtype=dtype).unsqueeze(1)
    dimensions = torch.arange(hidden_size, device=device, dtype=dtype).unsqueeze(0)
    angles = positions / torch.pow(torch.tensor(10000.0, device=device, dtype=dtype), (2 * torch.floor(dimensions / 2)) / hidden_size)
    encoding = torch.zeros((max_length, hidden_size), device=device, dtype=dtype)
    encoding[:, 0::2] = torch.sin(angles[:, 0::2])
    encoding[:, 1::2] = torch.cos(angles[:, 1::2])
    return encoding


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, max_length: int, dropout: float = 0.0):
        super().__init__()
        self.token = nn.Embedding(vocab_size, hidden_size)
        self.register_buffer("position", sinusoidal_position_encoding(max_length, hidden_size), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, sequence)")
        length = input_ids.shape[1]
        if length > self.position.shape[0]:
            raise ValueError(f"sequence length {length} exceeds max_length {self.position.shape[0]}")
        return self.dropout(self.token(input_ids) + self.position[:length].unsqueeze(0))


if __name__ == "__main__":
    layer = TokenAndPositionEmbedding(100, 32, 128)
    print(layer(torch.randint(0, 100, (4, 12))).shape)
