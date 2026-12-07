"""Flask A/B-роутер для двух версий модели из MLflow Registry.

Модель A — версия в стадии Production, модель B — в стадии Staging.
Доля трафика на B задаётся динамически (по умолчанию 30%) и распределяется
детерминированно по user_id: (user_id % 100) < доля. Детерминированность
важна: один и тот же пользователь всегда попадает в одну и ту же группу,
иначе сравнение моделей смешивается с разницей между пользователями.

Каждый запрос пишется в logs/ab_requests.csv: время, user_id, группа,
версия модели, предсказание, вероятность, признаки, задержка.
"""

from __future__ import annotations

import csv
import json
import threading
import time
from datetime import UTC, datetime

import mlflow
import pandas as pd
from flask import Flask, jsonify, request
from mlflow.tracking import MlflowClient

import config

app = Flask(__name__)

_lock = threading.Lock()
_state = {
    "models": {},  # "A"/"B" -> sklearn-пайплайн
    "versions": {},  # "A"/"B" -> номер версии в Registry
    "split_b": config.AB_SPLIT_B,
}
STATE_PATH = config.LOGS_DIR / "ab_config.json"
LOG_PATH = config.AB_LOG_PATH


def _load_models() -> dict:
    """Загружает актуальные версии Production и Staging из Registry."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    loaded = {}
    for stage, key in (("Production", "A"), ("Staging", "B")):
        versions = client.get_latest_versions(config.MODEL_NAME, stages=[stage])
        if not versions:
            print(f"[router] в стадии {stage} нет версий — группа {key} недоступна")
            continue
        version = versions[0].version
        loaded[key] = {
            "model": mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{stage}"),
            "version": version,
            "stage": stage,
        }
    return loaded


def _init_state() -> None:
    config.ensure_dirs()
    if STATE_PATH.exists():
        saved = json.loads(STATE_PATH.read_text())
        _state["split_b"] = float(saved.get("split_b", config.AB_SPLIT_B))
    models = _load_models()
    _state["models"] = {k: v["model"] for k, v in models.items()}
    _state["versions"] = {k: v["version"] for k, v in models.items()}
    _state["stages"] = {k: v["stage"] for k, v in models.items()}
    print(
        f"[router] загружены версии: {_state['versions']}, доля B={_state['split_b']}"
    )


def _write_log(row: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not LOG_PATH.exists()
    with _lock, LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _predict(model, features: dict) -> tuple[str, float]:
    frame = pd.DataFrame([features])
    # PyCaret-пайплайн кодирует классы в 0/1 и сам возвращает исходные метки
    # через predict, поэтому метку беру оттуда, а вероятность — по индексу 1
    # (порядок кодирования: bad=0, good=1)
    label = str(model.predict(frame)[0])
    proba = model.predict_proba(frame)[0]
    classes = list(getattr(model, "classes_", []))
    if "good" in classes:
        p_good = float(proba[classes.index("good")])
    else:
        p_good = float(proba[-1])
    return label, p_good


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "versions": _state.get("versions", {}),
            "stages": _state.get("stages", {}),
            "split_b": _state["split_b"],
        }
    )


@app.post("/predict")
def predict():
    payload = request.get_json(force=True, silent=True) or {}
    user_id = payload.get("user_id")
    features = payload.get("features")
    if user_id is None or not isinstance(features, dict):
        return jsonify({"error": "нужны поля user_id и features"}), 400

    group = "B" if (int(user_id) % 100) < round(_state["split_b"] * 100) else "A"
    if group not in _state["models"]:
        group = "A" if "A" in _state["models"] else "B"
    if not _state["models"]:
        return jsonify({"error": "модели не загружены"}), 503

    started = time.perf_counter()
    label, p_good = _predict(_state["models"][group], features)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    row = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "user_id": int(user_id),
        "ab_group": group,
        "model_version": _state["versions"].get(group),
        "prediction": label,
        "p_good": round(p_good, 6),
        "credit_amount": features.get("credit_amount"),
        "latency_ms": latency_ms,
        "features": json.dumps(features, ensure_ascii=False),
    }
    _write_log(row)
    return jsonify(
        {
            "user_id": int(user_id),
            "group": group,
            "model_version": row["model_version"],
            "prediction": label,
            "p_good": row["p_good"],
        }
    )


@app.get("/admin/state")
def admin_state():
    return jsonify(
        {
            "versions": _state.get("versions", {}),
            "stages": _state.get("stages", {}),
            "split_b": _state["split_b"],
        }
    )


@app.post("/admin/traffic")
def admin_traffic():
    payload = request.get_json(force=True, silent=True) or {}
    split = payload.get("split_b")
    if split is None or not (0 <= float(split) <= 1):
        return jsonify({"error": "нужно split_b в диапазоне 0..1"}), 400
    _state["split_b"] = float(split)
    STATE_PATH.write_text(json.dumps({"split_b": _state["split_b"]}, indent=2))
    return jsonify({"split_b": _state["split_b"]})


@app.post("/admin/reload")
def admin_reload():
    _init_state()
    return jsonify({"reloaded": True, "versions": _state["versions"]})


if __name__ == "__main__":
    _init_state()
    app.run(host="0.0.0.0", port=8080, threaded=True)
