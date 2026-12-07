"""Единая точка чтения настроек пайплайна.

Все параметры беру из переменных окружения (файл .env), чтобы переключение
порогов и адресов не требовало правки кода. Пути считаю от корня проекта —
так проект запускается и в контейнере Airflow, и локально.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
LOGS_DIR = Path(os.getenv("LOGS_DIR", ROOT / "logs"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "credit_scoring_retrain")
MODEL_NAME = os.getenv("MODEL_NAME", "credit_scoring_model")

# Порог PSI, выше которого считаю дрейф существенным (задание: PSI > 0.2)
DRIFT_PSI_THRESHOLD = float(os.getenv("DRIFT_PSI_THRESHOLD", "0.2"))
# Минимальная доля признаков с дрейфом, чтобы не срабатывать на единичный шум
DRIFT_FEATURE_SHARE = float(os.getenv("DRIFT_FEATURE_SHARE", "0.2"))
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "class")
PRIMARY_METRIC = os.getenv("PRIMARY_METRIC", "F1")

# Доля трафика на новую модель B (Staging) в A/B-роутере
AB_SPLIT_B = float(os.getenv("AB_SPLIT_B", "0.3"))
AB_LOG_PATH = Path(os.getenv("AB_LOG_PATH", LOGS_DIR / "ab_requests.csv"))

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)
