"""Reusable neural architectures."""
from __future__ import annotations

import torch
from torch import nn


class TabularMLP(nn.Module):
    """Binary classifier returning one raw logit per row."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.15):
        super().__init__()
        if input_dim < 1 or not hidden_dims or any(v < 1 for v in hidden_dims):
            raise ValueError("input_dim and hidden_dims must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)
