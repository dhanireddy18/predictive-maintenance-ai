"""Probability calibration (Platt scaling on the ensemble score).

Lives in its own tiny module so the pickled calibrator can be loaded by the API
(numpy + scikit-learn only). A smooth sigmoid keeps the full ranking resolution of
the model, unlike isotonic regression which merges borderline cases into flat steps.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


class PlattCalibrator:
    """Maps a raw model probability to a calibrated failure probability."""

    def fit(self, raw, y):
        self.lr_ = LogisticRegression(C=100.0, max_iter=5000).fit(_logit(raw), y)
        return self

    def predict(self, raw):
        return self.lr_.predict_proba(_logit(raw))[:, 1]
