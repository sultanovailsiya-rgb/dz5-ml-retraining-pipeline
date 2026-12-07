"""Airflow DAG: мониторинг дрейфа → переобучение → регистрация в Staging.

Запускается каждый день ночью, а также вручную (Trigger DAG) — так можно
проверить пайплайн «по требованию». Ключевое правило: переобучение
запускается ТОЛЬКО если проверка дрейфа подтвердила сдвиг выше порога.
Это и есть смысл сенсора: не тратить ресурсы на ежедневное обучение модели,
которая работает нормально.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def check_drift_task(**context) -> dict:
    """Задача 1: PSI/KS по эталону и текущим данным."""
    import pandas as pd

    import config
    from src.drift import detect_drift

    config.ensure_dirs()
    reference = pd.read_csv(config.DATA_DIR / "reference.csv")
    current = pd.read_csv(config.DATA_DIR / "current_retrain.csv")
    report = detect_drift(reference, current)

    out = config.LOGS_DIR / f"drift_report_{context['ds']}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    context["ti"].xcom_push(
        key="drift",
        value={
            "max_psi": report["max_psi"],
            "detected": report["drift_detected"],
            "n_drifted": report["n_drifted"],
            "report_path": str(out),
        },
    )
    print(
        f"[drift] max PSI={report['max_psi']}, дрейф={'ДА' if report['drift_detected'] else 'НЕТ'}"
    )
    return report["max_psi"]


def decide_branch(**context) -> str:
    """Задача 2: развилка по порогу дрейфа."""
    drift = context["ti"].xcom_pull(task_ids="check_data_drift", key="drift")
    print(f"[branch] решение по дрейфу: {drift}")
    return "retrain_auto_ml" if drift and drift["detected"] else "skip_retraining"


def retrain_task(**context) -> dict:
    """Задача 3: PyCaret AutoML на новых данных."""
    from src.train import train

    metrics = train()
    context["ti"].xcom_push(key="metrics", value=metrics)
    return metrics["mlflow_run_id"]


def register_task(**context) -> dict:
    """Задача 4: регистрация в Registry и перевод в Staging."""
    import config
    from src.registry import register

    metrics = context["ti"].xcom_pull(task_ids="retrain_auto_ml", key="metrics")
    if not metrics:
        metrics = json.loads((config.LOGS_DIR / "retrain_metrics.json").read_text())
    result = register(metrics["mlflow_run_id"], metrics)
    context["ti"].xcom_push(key="registry", value=result)
    return result["version"]


def notify_task(**context) -> None:
    """Итоговая задача: пишет короткую сводку прогона в лог."""
    import config

    drift = context["ti"].xcom_pull(task_ids="check_data_drift", key="drift")
    registry = context["ti"].xcom_pull(
        task_ids="register_model_staging", key="registry"
    )
    summary = {
        "ds": context["ds"],
        "drift": drift,
        "registered": registry,
        "ts": datetime.now().isoformat(timespec="seconds"),
    }
    path = config.LOGS_DIR / "dag_runs.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(f"[notify] {summary}")


default_args = {
    "owner": "ml",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="ml_retraining_pipeline",
    description="Дрейф → автоматическое переобучение (PyCaret) → MLflow Registry → Staging",
    default_args=default_args,
    schedule="0 3 * * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "retraining", "drift"],
) as dag:
    check_drift = PythonOperator(
        task_id="check_data_drift",
        python_callable=check_drift_task,
        doc_md="PSI по признакам и KS-тест для числовых; порог из DRIFT_PSI_THRESHOLD.",
    )

    branch = BranchPythonOperator(
        task_id="drift_threshold_branch",
        python_callable=decide_branch,
        doc_md="Переобучение только при max PSI > порога.",
    )

    retrain = PythonOperator(
        task_id="retrain_auto_ml",
        python_callable=retrain_task,
        execution_timeout=timedelta(hours=2),
        doc_md="PyCaret: setup → compare_models → finalize_model → save_model, лог в MLflow.",
    )

    register_model = PythonOperator(
        task_id="register_model_staging",
        python_callable=register_task,
        doc_md="Регистрация версии в MLflow Registry; Staging при сходном или лучшем качестве.",
    )

    skip = EmptyOperator(
        task_id="skip_retraining",
        doc_md="Дрейф не превышен — обучение не нужно, модель остаётся прежней.",
    )

    done = EmptyOperator(
        task_id="pipeline_done",
        trigger_rule="none_failed_min_one_success",
    )

    check_drift >> branch
    branch >> [retrain, skip]
    retrain >> register_model >> done
    skip >> done
