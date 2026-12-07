"""Симулятор потока заявок для A/B-теста.

Отправляет заявки из current_traffic.csv в Flask-роутер. Истинные ответы
(плохой/хороший кредит) записываю отдельным файлом: в реальной системе они
становятся известны позже, после погашения кредита, поэтому в лог роутера
они не попадают.
"""

from __future__ import annotations

import json
import sys
import time

import pandas as pd
import requests

import config

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/predict"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def main() -> None:
    config.ensure_dirs()
    # каждый полный прогон начинает лог заново, чтобы не смешивать раунды теста
    if not LIMIT and config.AB_LOG_PATH.exists():
        config.AB_LOG_PATH.unlink()
    df = pd.read_csv(config.DATA_DIR / "current_traffic.csv")
    if LIMIT:
        df = df.head(LIMIT)
    target = config.TARGET_COLUMN

    truth = []
    ok = 0
    started = time.time()
    for i, row in df.iterrows():
        user_id = 100000 + i
        features = {k: v for k, v in row.items() if k != target}
        resp = requests.post(
            URL, json={"user_id": int(user_id), "features": features}, timeout=20
        )
        resp.raise_for_status()
        ok += 1
        truth.append(
            {
                "user_id": int(user_id),
                "true_class": row[target],
                "credit_amount": row["credit_amount"],
            }
        )
        if ok % 50 == 0:
            print(f"[simulate] отправлено {ok}/{len(df)}")

    pd.DataFrame(truth).to_csv(config.LOGS_DIR / "ab_truth.csv", index=False)
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "requests": ok,
                "seconds": round(elapsed, 1),
                "rps": round(ok / elapsed, 1),
            }
        )
    )


if __name__ == "__main__":
    main()
