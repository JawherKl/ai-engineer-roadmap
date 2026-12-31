"""RNN/LSTM classifiers with optional padded-sequence lengths."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class _RecurrentClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 48, num_layers: int = 1,
                 bidirectional: bool = False, dropout: float = 0.0, kind: str = "lstm"):
        super().__init__()
        if min(input_size, hidden_size, num_layers) < 1:
            raise ValueError("input_size, hidden_size and num_layers must be positive")
        if kind not in {"rnn", "lstm"}:
            raise ValueError("kind must be 'rnn' or 'lstm'")
        recurrent_dropout = dropout if num_layers > 1 else 0.0
        self.kind = kind
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1
        if kind == "rnn":
            self.recurrent = nn.RNN(input_size, hidden_size, num_layers=num_layers,
                                    batch_first=True, nonlinearity="tanh",
                                    bidirectional=bidirectional, dropout=recurrent_dropout)
        else:
            self.recurrent = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                                      batch_first=True, bidirectional=bidirectional,
                                      dropout=recurrent_dropout)
        self.head = nn.Linear(hidden_size * self.num_directions, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Expected sequence input with shape [batch, time, features]")
        if lengths is not None:
            if lengths.ndim != 1 or len(lengths) != len(x):
                raise ValueError("lengths must have shape [batch]")
            if bool(torch.any(lengths < 1)) or bool(torch.any(lengths > x.shape[1])):
                raise ValueError("each sequence length must be between 1 and time_steps")
            packed = pack_padded_sequence(x, lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
            _, state = self.recurrent(packed)
        else:
            _, state = self.recurrent(x)
        hidden = state[0] if self.kind == "lstm" else state
        # [layers * directions, batch, hidden] -> final layer [batch, directions * hidden]
        batch_size = x.shape[0]
        hidden = hidden.reshape(self.num_layers, self.num_directions, batch_size, -1)[-1]
        hidden = hidden.transpose(0, 1).contiguous().reshape(batch_size, -1)
        return self.head(hidden).squeeze(-1)


class RNNClassifier(_RecurrentClassifier):
    def __init__(self, input_size: int, hidden_size: int = 48, num_layers: int = 1,
                 bidirectional: bool = False, dropout: float = 0.0):
        super().__init__(input_size, hidden_size, num_layers, bidirectional, dropout, kind="rnn")


class LSTMClassifier(_RecurrentClassifier):
    def __init__(self, input_size: int, hidden_size: int = 48, num_layers: int = 1,
                 bidirectional: bool = False, dropout: float = 0.0):
        super().__init__(input_size, hidden_size, num_layers, bidirectional, dropout, kind="lstm")
