import numpy as np
import pytest
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location("month5_drift", ROOT / "05-monitoring-databricks" / "drift.py")
mod = module_from_spec(spec)
spec.loader.exec_module(mod)

def test_same_distribution_has_low_psi():
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    b = rng.normal(size=2000)
    assert mod.population_stability_index(a, b) < 0.08

def test_shifted_distribution_is_detected():
    rng = np.random.default_rng(2)
    a = rng.normal(size=2000)
    b = rng.normal(loc=2.5, size=2000)
    assert mod.psi_status(mod.population_stability_index(a, b)) == "significant_shift"

def test_empty_inputs_are_rejected():
    with pytest.raises(ValueError):
        mod.population_stability_index([], [1, 2])

def test_report_names_shifted_features():
    report = mod.drift_report({"x": np.zeros(100) + 1}, {"x": np.zeros(100) + 10})
    assert report["shifted_features"] == ["x"]
