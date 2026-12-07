"""Подготовка данных для пайплайна.

Беру учебный датасет credit-g (кредитный скоринг, 1000 заявок) — он же был
в предыдущей работе по мониторингу, поэтому сравнение дрейфа осмысленное.
Делю на три части:

* reference.csv      — эталонная выборка, на ней обучаю стартовую модель;
* current_retrain.csv — новые заявки с дрейфом, на них переобучаю модель;
* current_traffic.csv — поток заявок для A/B-теста. Эту часть модель не видит
  при обучении, иначе тест был бы нечестным (утечка целевой переменной).

Дрейф имитирую тремя способами: сдвиг возраста, рост доли плохих заявок и
инфляция суммы кредита. Все преобразования под фиксированным seed — результат
повторяется.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

import config

SOURCE = config.DATA_DIR / "source_credit_g.csv"


def _stratified_split(
    df: pd.DataFrame, target: str, share: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит выборку с сохранением пропорции классов."""
    rng = np.random.default_rng(seed)
    parts_first, parts_second = [], []
    for _, group in df.groupby(target):
        idx = rng.permutation(len(group))
        n_first = round(len(group) * share)
        parts_first.append(group.iloc[idx[:n_first]])
        parts_second.append(group.iloc[idx[n_first:]])
    return pd.concat(parts_first), pd.concat(parts_second)


def _inject_drift(df: pd.DataFrame, target: str, seed: int) -> pd.DataFrame:
    """Вносит дрейф в новые данные.

    Сдвигаю признаки и меняю связь с целевой переменной:
      * возраст +8 лет (портфель клиентов повзрослел);
      * сумма кредита ×1.3, срок +20% (инфляция и более длинные займы);
      * у 55% заявок статус счёта заменяю на «нет счёта» — так выглядит
        смена канала привлечения: пришли заёмщики без истории по счёту;
      * в этом новом канале доля дефолтов выше: 40% заявок без счёта,
        которые раньше считались хорошими, помечаю плохими.

    Последний пункт — concept drift: меняется не только распределение
    признаков, но и сама связь «нет счёта → риск». Модель, обученная на
    старом периоде, такой зависимости не знает и на новых заявках ошибается.
    Дублирования строк нет: баланс меняется за счёт реальных меток, а не
    копий — иначе модель запоминает повторы.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()

    out["age"] = (
        np.clip(out["age"] + 8 + rng.normal(0, 2, len(out)), 18, 90).round().astype(int)
    )
    out["credit_amount"] = (out["credit_amount"] * 1.3).round().astype(int)
    out["duration"] = (out["duration"] * 1.2).round().astype(int)

    new_channel = rng.random(len(out)) < 0.55
    out.loc[new_channel, "checking_status"] = "no checking"

    rolls = rng.random(len(out))
    flips = new_channel & (out[target] == "good") & (rolls < 0.4)
    out.loc[flips, target] = "bad"
    return out.reset_index(drop=True)


def main() -> None:
    config.ensure_dirs()
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Нет исходного датасета {SOURCE}. Скопируйте credit_g.csv из ДЗ4 в data/."
        )
    df = pd.read_csv(SOURCE)
    target = config.TARGET_COLUMN
    if target not in df.columns:
        raise ValueError(f"В датасете нет целевой колонки {target}")

    # делю так, чтобы новых данных (переобучение + трафик) было заметно больше
    # эталона: AutoML на 200-300 строках нестабилен, а трафик нужен
    # репрезентативным для A/B-теста
    reference, rest = _stratified_split(df, target, 0.3, config.RANDOM_SEED)
    drifted = _inject_drift(rest, target, config.RANDOM_SEED)

    retrain, traffic = _stratified_split(drifted, target, 0.65, config.RANDOM_SEED)

    reference.to_csv(config.DATA_DIR / "reference.csv", index=False)
    retrain.to_csv(config.DATA_DIR / "current_retrain.csv", index=False)
    traffic.to_csv(config.DATA_DIR / "current_traffic.csv", index=False)

    print(
        f"reference:        {len(reference):4d} строк, bad={100 * (reference[target] == 'bad').mean():.1f}%"
    )
    print(
        f"current_retrain:  {len(retrain):4d} строк, bad={100 * (retrain[target] == 'bad').mean():.1f}%"
    )
    print(
        f"current_traffic:  {len(traffic):4d} строк, bad={100 * (traffic[target] == 'bad').mean():.1f}%"
    )
    print(
        f"средний возраст:  reference {reference['age'].mean():.1f}, new {retrain['age'].mean():.1f}"
    )


if __name__ == "__main__":
    random.seed(config.RANDOM_SEED)
    main()
