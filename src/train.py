"""Автоматический отбор и обучение модели через PyCaret.

Пайплайн: сравнение всех доступных алгоритмов (compare_models), финализация
лучшей модели на всех данных, сохранение в models/ и оценка на отложенной
выборке. Эксперимент целиком уходит в MLflow (log_experiment=True) — PyCaret
сам логирует параметры setup, метрики каждой модели и артефакт с финальной
моделью.

Отложенную выборку (holdout) выделяю ДО setup и в обучении её не использую:
иначе оценка была бы завышенной — модель уже видела эти строки при
финализации.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import config


def _calc_metrics(y_true: pd.Series, y_pred, y_proba) -> dict:
    labels = sorted(pd.unique(y_true))
    return {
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
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "roc_auc": round(
            float(roc_auc_score((y_true == "good").astype(int), y_proba)), 4
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "n_holdout": len(y_true),
    }


def train(reference_path: Path | None = None, current_path: Path | None = None) -> dict:
    from pycaret.classification import (  # импорт внутри функции: PyCaret тяжёлый
        compare_models,
        finalize_model,
        save_model,
        setup,
    )

    reference_path = reference_path or config.DATA_DIR / "reference.csv"
    current_path = current_path or config.DATA_DIR / "current_retrain.csv"
    config.ensure_dirs()

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    # По заданию модель переобучается НА НОВЫХ данных: смешивать со старым
    # эталоном нельзя — сигнал о новом канале размывается старыми заявками,
    # и модель перестаёт видеть реальный сдвиг. Отложенная выборка — из тех
    # же свежих данных, чтобы гейт отвечал на вопрос «как модель работает
    # на текущем периоде».
    current_train, holdout = train_test_split(
        current,
        test_size=0.2,
        stratify=current[config.TARGET_COLUMN],
        random_state=config.RANDOM_SEED,
    )
    train_df = current_train

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    # log_experiment=True — автологирование PyCaret в MLflow: параметры setup,
    # сравнительная таблица моделей и финальная модель
    setup(
        data=train_df,
        target=config.TARGET_COLUMN,
        session_id=config.RANDOM_SEED,
        log_experiment=True,
        experiment_name=config.MLFLOW_EXPERIMENT,
        log_plots=False,
        log_profile=False,
        verbose=False,
        fold=5,
        train_size=0.8,
    )
    print(f"[train] setup создан: {len(train_df)} строк, колонок {train_df.shape[1]}")

    best = compare_models(sort=config.PRIMARY_METRIC, n_select=1, fold=5, verbose=False)
    print(f"[train] лучшая модель: {type(best).__name__}")
    final = finalize_model(best)

    model_path = config.MODELS_DIR / "best_model"
    save_model(final, str(model_path))
    print(f"[train] модель сохранена: {model_path}.pkl")

    x_holdout = holdout.drop(columns=[config.TARGET_COLUMN])
    y_holdout = holdout[config.TARGET_COLUMN]
    y_pred = final.predict(x_holdout)
    y_proba = final.predict_proba(x_holdout)[:, 1]

    metrics = _calc_metrics(y_holdout, y_pred, y_proba)
    metrics["n_train"] = len(train_df)
    metrics["n_total"] = int(len(reference) + len(current))
    metrics["best_model"] = type(best).__name__

    # последний run PyCaret — в нём лежит артефакт с финальной моделью
    runs = mlflow.search_runs(
        experiment_names=[config.MLFLOW_EXPERIMENT], order_by=["start_time DESC"]
    )
    run_id = runs.iloc[0]["run_id"] if len(runs) else None

    if run_id:
        client = mlflow.tracking.MlflowClient()
        # логирую метрики напрямую в run PyCaret: активный run после setup
        # остаётся открытым, и fluent-API на нём падает «run is already active»
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                client.log_metric(run_id, name, value)
        client.set_tag(run_id, "pipeline_stage", "retrain")
        client.set_tag(run_id, "best_model", metrics["best_model"])
        artifacts = client.list_artifacts(run_id)
        has_model = any(a.path == "model" and a.is_dir for a in artifacts)
        if not has_model:
            # PyCaret мог не сохранить артефакт (зависит от версии и флагов) —
            # логирую модель отдельным run'ом, чтобы регистрация работала всегда
            mlflow.end_run()
            with mlflow.start_run(run_name="final_model_artifact"):
                mlflow.sklearn.log_model(final, artifact_path="model")
                mlflow.log_metrics(
                    {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
                )
                run_id = mlflow.active_run().info.run_id

    metrics["mlflow_run_id"] = run_id
    # holdout сохраняю отдельным файлом: quality gate в registry сравнивает
    # новую и текущую Production-модели на одних и тех же свежих данных
    holdout.to_csv(config.LOGS_DIR / "registry_holdout.csv", index=False)
    out = config.LOGS_DIR / "retrain_metrics.json"
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {k: v for k, v in metrics.items() if not isinstance(v, list)},
            ensure_ascii=False,
            indent=2,
        )
    )
    return metrics


if __name__ == "__main__":
    try:
        train()
    except Exception as exc:
        print(f"[train] ОШИБКА: {exc}", file=sys.stderr)
        raise
