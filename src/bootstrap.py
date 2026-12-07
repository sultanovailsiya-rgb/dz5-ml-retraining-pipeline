"""Стартовая модель: обучение на эталонных данных и назначение Production.

Это состояние «до переобучения»: модель A, с которой сравнивается новая
модель B. Скрипт нужен один раз при развёртывании стенда — дальше модель
обновляет DAG переобучения.
"""

from __future__ import annotations

import json

import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import config


def main() -> None:
    from pycaret.classification import compare_models, finalize_model, save_model, setup

    config.ensure_dirs()
    reference = pd.read_csv(config.DATA_DIR / "reference.csv")
    train_df, holdout = train_test_split(
        reference,
        test_size=0.2,
        stratify=reference[config.TARGET_COLUMN],
        random_state=config.RANDOM_SEED,
    )

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("credit_scoring_baseline")

    setup(
        data=train_df,
        target=config.TARGET_COLUMN,
        session_id=config.RANDOM_SEED,
        log_experiment=True,
        experiment_name="credit_scoring_baseline",
        log_plots=False,
        log_profile=False,
        verbose=False,
        fold=5,
    )
    best = compare_models(sort=config.PRIMARY_METRIC, n_select=1, fold=5, verbose=False)
    final = finalize_model(best)
    save_model(final, str(config.MODELS_DIR / "baseline_model"))

    x_holdout = holdout.drop(columns=[config.TARGET_COLUMN])
    y_holdout = holdout[config.TARGET_COLUMN]
    pred = final.predict(x_holdout)
    proba = final.predict_proba(x_holdout)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_holdout, pred)), 4),
        "precision_macro": round(
            float(precision_score(y_holdout, pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_holdout, pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_holdout, pred, average="macro", zero_division=0)), 4
        ),
        "roc_auc": round(
            float(roc_auc_score((y_holdout == "good").astype(int), proba)), 4
        ),
        "model": type(best).__name__,
    }

    runs = mlflow.search_runs(
        experiment_names=["credit_scoring_baseline"], order_by=["start_time DESC"]
    )
    run_id = runs.iloc[0]["run_id"]
    client = mlflow.tracking.MlflowClient()
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            client.log_metric(run_id, name, value)
    client.set_tag(run_id, "pipeline_stage", "baseline")
    if not any(a.path == "model" for a in client.list_artifacts(run_id)):
        mlflow.end_run()
        with mlflow.start_run(run_name="baseline_model_artifact"):
            mlflow.sklearn.log_model(final, artifact_path="model")
            mlflow.log_metrics(metrics)
            run_id = mlflow.active_run().info.run_id

    mv = mlflow.register_model(f"runs:/{run_id}/model", config.MODEL_NAME)
    client.transition_model_version_stage(
        config.MODEL_NAME, mv.version, "Production", archive_existing_versions=True
    )
    client.update_model_version(
        name=config.MODEL_NAME,
        version=mv.version,
        description="Стартовая модель A, обучена на эталонной выборке (reference.csv).",
    )

    (config.LOGS_DIR / "baseline_metrics.json").write_text(
        json.dumps({**metrics, "run_id": run_id}, indent=2)
    )
    print(
        json.dumps(
            {"version": mv.version, "stage": "Production", **metrics},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
