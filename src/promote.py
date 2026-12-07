"""Перевод модели B из Staging в Production по итогам A/B-теста.

Это единственный шаг, где стадия Production меняется автоматически:
решение принимается по результатам отчёта src/ab_analysis.py, а не по
желанию. При отказе модель остаётся в Staging, Production не трогаю.

Версию беру из registry_result.json — это именно та модель, которую
проверял A/B-тест. Старые версии, оставшиеся в Staging от предыдущих
прогонов, не должны попасть в Production по ошибке, поэтому ориентируюсь
на конкретную версию, а не на «последнюю в Staging».
"""

from __future__ import annotations

import json

import mlflow
from mlflow.tracking import MlflowClient

import config


def promote() -> dict:
    results = json.loads((config.REPORTS_DIR / "ab_results.json").read_text())
    registry = json.loads((config.LOGS_DIR / "registry_result.json").read_text())
    decision = results["decision"]
    version = registry["version"]

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    current = client.get_model_version(config.MODEL_NAME, version)

    if not decision.get("promote_to_production"):
        outcome = {
            "promoted": False,
            "version": version,
            "reason": "A/B-тест не подтвердил улучшение",
        }
    else:
        if current.current_stage != "Production":
            client.transition_model_version_stage(
                config.MODEL_NAME, version, "Production", archive_existing_versions=True
            )
        client.update_model_version(
            name=config.MODEL_NAME,
            version=version,
            description="Переведена в Production по итогам A/B-теста.",
        )
        # версии, задержавшиеся в Staging от прошлых прогонов, уходят в архив,
        # чтобы Staging оставался пустым до следующего релиза
        for mv in client.search_model_versions(f"name='{config.MODEL_NAME}'"):
            if mv.version != version and mv.current_stage == "Staging":
                client.transition_model_version_stage(
                    config.MODEL_NAME, mv.version, "Archived"
                )
        outcome = {
            "promoted": True,
            "version": version,
            "already_production": current.current_stage == "Production",
            "f1_macro": results["groups"].get("B", {}).get("f1_macro"),
        }

    (config.LOGS_DIR / "promotion.json").write_text(
        json.dumps(outcome, ensure_ascii=False, indent=2)
    )
    print(json.dumps(outcome, ensure_ascii=False, indent=2))
    return outcome


if __name__ == "__main__":
    promote()
