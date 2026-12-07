"""Анализ результатов A/B-теста.

Считаю по группам A и B:
  * ML-метрики: accuracy, precision/recall/F1 (macro), ROC AUC по вероятности;
  * статистическую значимость: t-тест для сравнения средних долей верных
    предсказаний и chi-square для таблицы «группа × верно/неверно»;
  * бизнес-метрики: доля одобрений, конверсия одобренных, приблизительный
    эффект на выручку (proxy: маржа по выданным кредитам минус потери).

Результат сохраняю в reports/ab_results.json и краткий отчёт в reports/ab_report.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config

# допущения для приблизительной оценки выручки
MARGIN_RATE = 0.12  # процентная маржа по выданному кредиту
LOSS_GIVEN_DEFAULT = 0.6  # доля потерь при дефолте (LGD)


def _metrics(df: pd.DataFrame) -> dict:
    y_true = df["true_class"]
    y_pred = df["prediction"]
    y_score = df["p_good"]
    return {
        "n": len(df),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "roc_auc": round(
            float(roc_auc_score((y_true == "good").astype(int), y_score)), 4
        ),
    }


def _business(df: pd.DataFrame) -> dict:
    approved = df[df["prediction"] == "good"]
    approved_amount = approved["credit_amount"].astype(float)

    approval_rate = len(approved) / len(df)
    conversion = (
        float((approved["true_class"] == "good").mean()) if len(approved) else 0.0
    )
    bad_amount = (
        approved.loc[approved["true_class"] == "bad", "credit_amount"]
        .astype(float)
        .sum()
    )
    revenue = approved_amount.sum() * MARGIN_RATE - bad_amount * LOSS_GIVEN_DEFAULT
    return {
        "approval_rate": round(approval_rate, 4),
        "conversion_rate": round(conversion, 4),
        "approved_amount": round(float(approved_amount.sum()), 1),
        "revenue_proxy": round(float(revenue), 1),
    }


def analyze(requests_path=None, truth_path=None, out_dir=None) -> dict:
    requests_path = requests_path or config.AB_LOG_PATH
    truth_path = truth_path or config.LOGS_DIR / "ab_truth.csv"
    out_dir = out_dir or config.REPORTS_DIR

    req = pd.read_csv(requests_path)
    truth = pd.read_csv(truth_path)
    df = req.merge(truth, on="user_id", how="inner", suffixes=("", "_truth"))
    df["correct"] = (df["prediction"] == df["true_class"]).astype(int)

    groups = {g: _metrics(sub) for g, sub in df.groupby("ab_group")}
    business = {g: _business(sub) for g, sub in df.groupby("ab_group")}

    a, b = df[df["ab_group"] == "A"], df[df["ab_group"] == "B"]
    result: dict = {"groups": groups, "business": business, "total_requests": len(df)}

    if len(a) and len(b):
        t = ttest_ind(a["correct"], b["correct"], equal_var=False)
        table = pd.crosstab(df["ab_group"], df["correct"])
        chi2, p_chi, _, _ = chi2_contingency(table)
        table_approval = pd.crosstab(df["ab_group"], df["prediction"])
        _, p_app, _, _ = chi2_contingency(table_approval)
        result["statistics"] = {
            "t_stat": round(float(t.statistic), 4),
            "t_pvalue": round(float(t.pvalue), 4),
            "chi2_correct": round(float(chi2), 4),
            "chi2_correct_pvalue": round(float(p_chi), 4),
            "chi2_approval_pvalue": round(float(p_app), 4),
            "correct_table": table.to_dict(),
        }
        f1_a, f1_b = groups["A"]["f1_macro"], groups["B"]["f1_macro"]
        better = f1_b >= f1_a - 1e-9
        no_significant_loss = not (
            t.pvalue < 0.05 and a["correct"].mean() > b["correct"].mean()
        )
        result["decision"] = {
            "f1_improved": bool(better),
            "f1_delta": round(f1_b - f1_a, 4),
            "no_significant_degradation": bool(no_significant_loss),
            "promote_to_production": bool(better and no_significant_loss),
        }
    else:
        result["decision"] = {
            "promote_to_production": False,
            "reason": "нет данных одной из групп",
        }

    config.ensure_dirs()
    (out_dir / "ab_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )
    _write_markdown(result, out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _write_markdown(result: dict, out_dir=None) -> None:
    g, b, s = result["groups"], result["business"], result.get("statistics", {})
    d = result["decision"]
    lines = [
        "# Результаты A/B-теста",
        "",
        f"Всего запросов: {result['total_requests']}.",
        "",
        "## ML-метрики",
        "",
        "| Метрика | A (Production) | B (Staging) | Разница |",
        "|---|---|---|---|",
    ]
    for key in (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc",
        "n",
    ):
        if key in g.get("A", {}) and key in g.get("B", {}):
            va, vb = g["A"][key], g["B"][key]
            lines.append(f"| {key} | {va} | {vb} | {round(vb - va, 4)} |")
    lines += [
        "",
        "## Статистическая значимость",
        "",
        f"- t-тест по доле верных предсказаний: t = {s.get('t_stat')}, p = {s.get('t_pvalue')}",
        f"- chi-square (группа × верно/неверно): p = {s.get('chi2_correct_pvalue')}",
        f"- chi-square (группа × одобрено/отказ): p = {s.get('chi2_approval_pvalue')}",
        "",
        "## Бизнес-метрики",
        "",
        "| Метрика | A | B |",
        "|---|---|---|",
    ]
    for key in ("approval_rate", "conversion_rate", "approved_amount", "revenue_proxy"):
        if key in b.get("A", {}) and key in b.get("B", {}):
            lines.append(f"| {key} | {b['A'][key]} | {b['B'][key]} |")
    lines += [
        "",
        "## Вывод",
        "",
        f"- F1 вырос: {'да' if d.get('f1_improved') else 'нет'} (дельта {d.get('f1_delta')}).",
        f"- Значимой деградации нет: {'да' if d.get('no_significant_degradation') else 'нет'}.",
        "- Переводить B в Production: "
        + ("да" if d.get("promote_to_production") else "нет")
        + ".",
        "",
    ]
    (Path(out_dir or config.REPORTS_DIR) / "ab_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


if __name__ == "__main__":
    analyze()
