"""Регистрация модели в MLflow Model Registry.

Сценарий стадий модели:
  * после переобучения новая версия и текущая Production-версия оцениваются
    на ОДНОМ И ТОМ ЖЕ свежем holdout (logs/registry_holdout.csv) — иначе
    сравнение некорректно: модели обучены на разных данных и на разных
    выборках показывают несравнимые метрики;
  * если качество не хуже Production с допуском tolerance — Staging;
  * Production присваивается только после успешного A/B-теста (src/promote.py).

Допуск нужен потому, что метрика на небольшом holdout шумит: падение в
пределах двух пунктов F1 деградацией не считаю.
"""

from __future__ import annotations

import json

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config

TOLERANCE = 0.02


def _eval_model(model, holdout: pd.DataFrame) -> dict:
    x = holdout.drop(columns=[config.TARGET_COLUMN])
    y = holdout[config.TARGET_COLUMN]
    pred = model.predict(x)
    proba = model.predict_proba(x)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision_macro": round(
            float(precision_score(y, pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y, pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y, pred, average="macro", zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score((y == "good").astype(int), proba)), 4),
    }


def register(run_id: str, metrics: dict, tolerance: float = TOLERANCE) -> dict:
    """Регистрирует модель и решает, ставить ли её в Staging."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    holdout = pd.read_csv(config.LOGS_DIR / "registry_holdout.csv")

    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri, config.MODEL_NAME)
    client.set_model_version_tag(config.MODEL_NAME, mv.version, "source_run", run_id)

    new_model = mlflow.sklearn.load_model(model_uri)
    new_metrics = _eval_model(new_model, holdout)

    prod_metrics = None
    prod_versions = client.get_latest_versions(config.MODEL_NAME, stages=["Production"])
    if prod_versions:
        prod_model = mlflow.sklearn.load_model(
            f"models:/{config.MODEL_NAME}/Production"
        )
        prod_metrics = _eval_model(prod_model, holdout)

    baseline = prod_metrics["f1_macro"] if prod_metrics else None
    new_f1 = new_metrics["f1_macro"]

    if baseline is None or new_f1 >= baseline - tolerance:
        client.transition_model_version_stage(
            name=config.MODEL_NAME,
            version=mv.version,
            stage="Staging",
            archive_existing_versions=False,
        )
        stage = "Staging"
        passed = True
    else:
        client.transition_model_version_stage(
            name=config.MODEL_NAME,
            version=mv.version,
            stage="Archived",
            archive_existing_versions=False,
        )
        stage = "Archived"
        passed = False

    client.update_model_version(
        name=config.MODEL_NAME,
        version=mv.version,
        description=f"Переобучение после дрейфа. На общем holdout: macro F1={new_f1} "
        f"(Production — {baseline}). Модель {metrics.get('best_model')}. Стадия: {stage}.",
    )

    result = {
        "version": str(mv.version),
        "stage": stage,
        "quality_gate_passed": passed,
        "new_metrics": new_metrics,
        "production_metrics": prod_metrics,
        "f1_delta": round(new_f1 - baseline, 4) if baseline is not None else None,
        "tolerance": tolerance,
        "holdout_size": len(holdout),
    }
    (config.LOGS_DIR / "registry_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not passed:
        raise RuntimeError(
            "Quality gate не пройден: новая модель хуже Production больше чем на допуск. "
            "Версия отправлена в Archived, Staging не назначен."
        )
    return result


def main() -> None:
    metrics = json.loads((config.LOGS_DIR / "retrain_metrics.json").read_text())
    register(metrics["mlflow_run_id"], metrics)


if __name__ == "__main__":
    main()
