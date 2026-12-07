"""Проверка детектора дрейфа на синтетических данных."""

import numpy as np
import pandas as pd

from src.drift import detect_drift


def _frame(seed: int, shift: float = 0.0, n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.normal(35 + shift, 8, n).round(),
            "credit_amount": rng.lognormal(8, 0.7, n).round(),
            "purpose": rng.choice(["car", "radio/tv", "education"], n),
            "class": rng.choice(["good", "bad"], n, p=[0.7, 0.3]),
        }
    )


def test_psi_stable_distribution():
    ref = _frame(1)
    cur = _frame(2)
    report = detect_drift(ref, cur)
    assert report["max_psi"] < 0.2
    assert report["drift_detected"] is False


def test_psi_detects_shift():
    ref = _frame(1)
    cur = _frame(2, shift=12)
    report = detect_drift(ref, cur)
    assert report["max_psi"] > 0.2
    assert report["drift_detected"] is True
    assert "age" in report["drifted_features"]


def test_threshold_is_configurable():
    ref = _frame(1)
    cur = _frame(2, shift=3)
    loose = detect_drift(ref, cur, threshold=10.0)
    assert loose["drift_detected"] is False
