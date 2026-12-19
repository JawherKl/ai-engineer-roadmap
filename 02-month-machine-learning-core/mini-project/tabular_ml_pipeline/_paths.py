"""Central sys.path setup: makes Month 2 sibling modules importable.

Importing this module anywhere in tabular_ml_pipeline configures the paths.
"""
import sys
from pathlib import Path

_M2_ROOT = Path(__file__).resolve().parents[2]  # .../02-month-machine-learning-core

for _sub in ["01-regression", "02-decision-trees-random-forest",
             "03-metrics-evaluation", "04-optimization", "implementations"]:
    _p = str(_M2_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Also make the mini-project dir importable so tabular_ml_pipeline is a package
_MINI = str(Path(__file__).resolve().parents[1])
if _MINI not in sys.path:
    sys.path.insert(0, _MINI)