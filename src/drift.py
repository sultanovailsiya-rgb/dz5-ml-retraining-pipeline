"""Проверка дрейфа данных: PSI, KS-тест и сдвиг среднего.

Идея: строю границы бинов по эталонной выборке, затем сравниваю долю
наблюдений в каждом бине у новой выборки. PSI (population stability index)
= сумма (p_i - q_i) * ln(p_i / q_i). Ноль — распределения одинаковые,
0.1 — небольшие изменения, выше 0.2 — существенный дрейф (порог беру из .env).

PSI хорошо работает и для категориальных признаков — для них бинами служат
сами категории. Дополнительно считаю KS-тест (колмогоров-смирнов) для числовых
признаков: он чувствителен к форме распределения, а не только к долям бинов.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import config

EPS = 1e-6


def _psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        # мало уникальных значений — сравниваю как категориальный признак
        return _psi_categorical(reference.astype(str), current.astype(str))
    ref_hist = np.histogram(reference.dropna(), bins=edges)[0]
    cur_hist = np.histogram(current.dropna(), bins=edges)[0]
    ref_share = np.maximum(ref_hist / max(len(reference.dropna()), 1), EPS)
    cur_share = np.maximum(cur_hist / max(len(current.dropna()), 1), EPS)
    return float(np.sum((ref_share - cur_share) * np.log(ref_share / cur_share)))


def _psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    categories = reference.astype(str).unique()
    ref_counts = reference.astype(str).value_counts()
    cur_counts = current.astype(str).value_counts()
    psi = 0.0
    for cat in categories:
        p = max(ref_counts.get(cat, 0) / len(reference), EPS)
        q = max(cur_counts.get(cat, 0) / len(current), EPS)
        psi += (p - q) * np.log(p / q)
    # значения, которых не было в эталоне, тоже дают вклад
    unseen = set(cur_counts.index) - set(categories)
    for cat in unseen:
        q = max(cur_counts.get(cat, 0) / len(current), EPS)
        psi += q * np.log(q / EPS)
    return float(psi)


def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, threshold: float | None = None
) -> dict[str, Any]:
    """Возвращает отчёт по каждому признаку и общее решение о дрейфе."""
    threshold = config.DRIFT_PSI_THRESHOLD if threshold is None else threshold
    target = config.TARGET_COLUMN
    features = [c for c in reference.columns if c != target and c in current.columns]

    rows = []
    for col in features:
        if pd.api.types.is_numeric_dtype(reference[col]):
            psi = _psi_numeric(reference[col], current[col])
            ks = ks_2samp(reference[col].dropna(), current[col].dropna())
            shift = float(current[col].mean() - reference[col].mean())
            rel_shift = shift / (abs(reference[col].mean()) + EPS)
            rows.append(
                {
                    "feature": col,
                    "kind": "numeric",
                    "psi": round(psi, 4),
                    "ks_stat": round(float(ks.statistic), 4),
                    "ks_pvalue": float(ks.pvalue),
                    "mean_ref": round(float(reference[col].mean()), 3),
                    "mean_cur": round(float(current[col].mean()), 3),
                    "rel_mean_shift": round(rel_shift, 4),
                }
            )
        else:
            psi = _psi_categorical(reference[col], current[col])
            rows.append(
                {
                    "feature": col,
                    "kind": "categorical",
                    "psi": round(psi, 4),
                    "ks_stat": None,
                    "ks_pvalue": None,
                    "mean_ref": None,
                    "mean_cur": None,
                    "rel_mean_shift": None,
                }
            )

    # дрейф цели: изменение доли плохих заявок
    target_shift = None
    if target in reference.columns and target in current.columns:
        ref_bad = float((reference[target] == "bad").mean())
        cur_bad = float((current[target] == "bad").mean())
        target_shift = {
            "ref_bad_share": round(ref_bad, 4),
            "cur_bad_share": round(cur_bad, 4),
            "delta": round(cur_bad - ref_bad, 4),
        }

    rows.sort(key=lambda r: r["psi"], reverse=True)
    max_psi = max(r["psi"] for r in rows) if rows else 0.0
    drifted = [r["feature"] for r in rows if r["psi"] > threshold]
    detected = bool(max_psi > threshold)

    return {
        "threshold": threshold,
        "max_psi": round(max_psi, 4),
        "n_features": len(rows),
        "n_drifted": len(drifted),
        "drifted_features": drifted,
        "drift_detected": detected,
        "target_shift": target_shift,
        "features": rows,
    }


def main() -> None:
    config.ensure_dirs()
    reference = pd.read_csv(config.DATA_DIR / "reference.csv")
    current = pd.read_csv(config.DATA_DIR / "current_retrain.csv")
    report = detect_drift(reference, current)
    out = config.LOGS_DIR / "drift_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "features"},
            ensure_ascii=False,
            indent=2,
        )
    )
    print("\nТоп признаков по PSI:")
    for r in report["features"][:8]:
        print(f"  {r['feature']:<22} PSI={r['psi']:<8} kind={r['kind']}")
    print(f"\nОтчёт сохранён: {out}")


if __name__ == "__main__":
    main()
