"""Standalone import-friendly aliases for the reusable RNN and LSTM models."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from implementations.sequence_models import RNNClassifier, LSTMClassifier  # noqa: E402

__all__ = ["RNNClassifier", "LSTMClassifier"]
