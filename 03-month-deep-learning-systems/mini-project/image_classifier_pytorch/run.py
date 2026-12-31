"""Roadmap-compatible entrypoint for the Month 3 image-classifier project."""
from __future__ import annotations

from pathlib import Path
import runpy

SCRIPT = Path(__file__).resolve().parents[2] / "03-cnns-vision" / "train_digits_cnn.py"
if not SCRIPT.exists():
    raise FileNotFoundError(f"CNN training script not found: {SCRIPT}")
runpy.run_path(str(SCRIPT), run_name="__main__")
