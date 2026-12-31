"""Model factories for the churn mini-project."""
from __future__ import annotations

from implementations.models import TabularMLP
from implementations.sequence_models import LSTMClassifier


def build_mlp(input_dim: int) -> TabularMLP:
    return TabularMLP(input_dim=input_dim, hidden_dims=(64, 32), dropout=0.15)


def build_lstm(input_size: int = 3) -> LSTMClassifier:
    return LSTMClassifier(input_size=input_size, hidden_size=40, num_layers=1, dropout=0.0)
