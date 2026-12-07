# -*- coding: utf-8 -*-
"""Графики для отчёта и презентации: PSI по признакам и сравнение A/B."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd

import config


def psi_chart() -> Path:
    report = json.loads((config.LOGS_DIR / "drift_report.json").read_text())
    rows = sorted(report["features"], key=lambda r: r["psi"], reverse=True)[:10]
    names, values = [r["feature"] for r in rows], [r["psi"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    colors = ["#c0392b" if v > report["threshold"] else "#95a5a6" for v in values]
    ax.barh(list(reversed(names)), list(reversed(values)), color=list(reversed(colors)))
    ax.axvline(report["threshold"], color="#2c3e50", linestyle="--", linewidth=1)
    ax.text(report["threshold"] + 0.05, 0.2, f"порог {report['threshold']}", fontsize=8, color="#2c3e50")
    ax.set_xlabel("PSI (индекс стабильности популяции)")
    ax.set_title("Дрейф признаков: PSI на новых заявках")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = config.REPORTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "drift_psi.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def ab_chart() -> Path:
    results = json.loads((config.REPORTS_DIR / "ab_results.json").read_text())
    metrics = [("accuracy", "accuracy\n(доля верных)"), ("f1_macro", "F1 (macro)"), ("roc_auc", "ROC AUC")]
    a = [results["groups"]["A"][m] for m, _ in metrics]
    b = [results["groups"]["B"][m] for m, _ in metrics]

    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=160)
    x = range(len(metrics))
    width = 0.36
    ax.bar([i - width / 2 for i in x], a, width, label="A (Production)", color="#7f8c8d")
    ax.bar([i + width / 2 for i in x], b, width, label="B (Staging)", color="#2980b9")
    ax.set_xticks(list(x))
    ax.set_xticklabels([label for _, label in metrics], fontsize=9)
    ax.set_ylim(0, 0.8)
    ax.set_title("A/B-тест: качество моделей на трафике")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    for i, (va, vb) in enumerate(zip(a, b)):
        ax.text(i - width / 2, va + 0.01, f"{va:.3f}", ha="center", fontsize=8)
        ax.text(i + width / 2, vb + 0.01, f"{vb:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    path = config.REPORTS_DIR / "figures" / "ab_metrics.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def business_table() -> Path:
    results = json.loads((config.REPORTS_DIR / "ab_results.json").read_text())
    a = results["business"]["A"]
    b = results["business"]["B"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8), dpi=160, gridspec_kw={"width_ratios": [2, 1]})

    # доли: одобрение и конверсия
    labels = ["доля одобрений", "конверсия\nодобренных"]
    values_a = [a["approval_rate"], a["conversion_rate"]]
    values_b = [b["approval_rate"], b["conversion_rate"]]
    x = range(len(labels))
    width = 0.34
    ax1.bar([i - width / 2 for i in x], values_a, width, label="A", color="#7f8c8d")
    ax1.bar([i + width / 2 for i in x], values_b, width, label="B", color="#27ae60")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 1)
    ax1.set_title("Доли", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    for i, (va, vb) in enumerate(zip(values_a, values_b)):
        ax1.text(i - width / 2, va + 0.02, f"{va:.2f}", ha="center", fontsize=8)
        ax1.text(i + width / 2, vb + 0.02, f"{vb:.2f}", ha="center", fontsize=8)

    # сумма одобренных кредитов
    amounts = [a["approved_amount"] / 1000, b["approved_amount"] / 1000]
    ax2.bar([0], [amounts[0]], 0.55, color="#7f8c8d")
    ax2.bar([1], [amounts[1]], 0.55, color="#27ae60")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["A", "B"], fontsize=9)
    ax2.set_title("Одобрено, тыс.", fontsize=10)
    ax2.grid(axis="y", alpha=0.3)
    for i, v in enumerate(amounts):
        ax2.text(i, v + 3, f"{v:.0f}", ha="center", fontsize=8)

    fig.suptitle("Бизнес-метрики A/B-теста", fontsize=11)
    fig.tight_layout()
    path = config.REPORTS_DIR / "figures" / "business_metrics.png"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    for p in (psi_chart(), ab_chart(), business_table()):
        print(p)
    print(pd.__version__)
