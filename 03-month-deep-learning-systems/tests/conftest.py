from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "01-neural-networks-backprop"))
sys.path.insert(0, str(ROOT / "03-cnns-vision"))
sys.path.insert(0, str(ROOT / "04-rnns-sequences"))
sys.path.insert(0, str(ROOT / "mini-project"))
