"""Quality gate for the committed model. Fails if the model file is stale or its quality regresses.
Run:  python -m unittest tests.test_model_quality -v
"""
import json
import sys
import unittest
from pathlib import Path

import joblib
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ModelQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ROOT / "models" / "model.joblib")
        cls.m = cls.bundle["metrics"]

    def test_library_versions_match_requirements(self):
        pins = dict(l.strip().split("==") for l in (ROOT / "requirements.txt").read_text().splitlines() if "==" in l)
        self.assertEqual(self.bundle["sklearn_version"], pins["scikit-learn"])
        self.assertEqual(sklearn.__version__, pins["scikit-learn"])

    def test_headline_metrics_floor(self):
        h = self.m["headline"]
        self.assertGreaterEqual(h["recall"], 0.80)
        self.assertGreaterEqual(h["precision"], 0.70)
        self.assertGreaterEqual(h["roc_auc"], 0.95)
        self.assertGreaterEqual(h["f2"], 0.78)

    def test_improves_on_baseline(self):
        self.assertGreater(self.m["headline"]["recall"], self.m["baseline"]["recall"] + 0.15)
        self.assertLess(self.m["headline"]["brier"], self.m["improved_at_0.5"]["brier"])   # calibration helped

    def test_registry_matches_model(self):
        reg = json.loads((ROOT / "models" / "registry.json").read_text())
        self.assertEqual(reg[-1]["trained_at"], self.bundle["trained_at"])

    def test_dangerous_failure_modes_are_found(self):
        for mode in ("HDF", "PWF", "OSF"):
            self.assertGreaterEqual(self.m["modes"][mode]["recall"], 0.9, mode)


if __name__ == "__main__":
    unittest.main()
