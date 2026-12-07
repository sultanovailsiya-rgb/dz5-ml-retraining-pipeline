"""Проверка анализа A/B-теста на синтетических данных."""

import json

import numpy as np
import pandas as pd

from src.ab_analysis import analyze


def _make(paths, accuracy_a: float, accuracy_b: float, n: int = 400):
    """Строит логи так, чтобы группа A ошибалась в (1-accuracy_a) части заявок."""
    rng = np.random.default_rng(0)
    rows, truth = [], []
    for i in range(n):
        user_id = 100000 + i
        group = "B" if i % 100 < 30 else "A"  # 70/30, как в роутере
        true_class = "good" if rng.random() < 0.5 else "bad"
        acc = accuracy_b if group == "B" else accuracy_a
        predicted = (
            true_class
            if rng.random() < acc
            else ("bad" if true_class == "good" else "good")
        )
        rows.append(
            {
                "ts": "2026-12-07T20:00:00+00:00",
                "user_id": user_id,
                "ab_group": group,
                "model_version": 2 if group == "B" else 1,
                "prediction": predicted,
                "p_good": 0.7 if predicted == "good" else 0.3,
                "credit_amount": 2000,
                "latency_ms": 12,
                "features": "{}",
            }
        )
        truth.append(
            {"user_id": user_id, "true_class": true_class, "credit_amount": 2000}
        )
    pd.DataFrame(rows).to_csv(paths / "requests.csv", index=False)
    pd.DataFrame(truth).to_csv(paths / "truth.csv", index=False)
    return paths / "requests.csv", paths / "truth.csv"


def test_better_model_is_promoted(tmp_path):
    req, truth = _make(tmp_path, accuracy_a=0.6, accuracy_b=0.85)
    result = analyze(req, truth, out_dir=tmp_path)
    assert result["groups"]["B"]["accuracy"] > result["groups"]["A"]["accuracy"]
    assert result["decision"]["promote_to_production"] is True
    assert (
        json.loads((tmp_path / "ab_results.json").read_text())["decision"][
            "promote_to_production"
        ]
        is True
    )


def test_worse_model_is_not_promoted(tmp_path):
    req, truth = _make(tmp_path, accuracy_a=0.85, accuracy_b=0.6)
    result = analyze(req, truth, out_dir=tmp_path)
    assert result["decision"]["promote_to_production"] is False
