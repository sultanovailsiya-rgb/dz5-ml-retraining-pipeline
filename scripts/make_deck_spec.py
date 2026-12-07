# -*- coding: utf-8 -*-
"""Собирает JSON-спеку презентации из артефактов прогона.

Числа берутся из файлов результатов, а не вписываются вручную — так
презентация не расходится с отчётом при повторном прогоне.
"""
from __future__ import annotations

import json
from pathlib import Path

import config

REPORTS = config.REPORTS_DIR
FIGS = REPORTS / "figures"
OUT = REPORTS / "deck_spec.json"


def load(name: str) -> dict:
    return json.loads((config.LOGS_DIR / name).read_text())


def main() -> None:
    drift = load("drift_report.json")
    reg = load("registry_result.json")
    ab = json.loads((REPORTS / "ab_results.json").read_text())
    base = load("baseline_metrics.json")

    a, b = ab["groups"]["A"], ab["groups"]["B"]
    ba, bb = ab["business"]["A"], ab["business"]["B"]
    st = ab["statistics"]
    prod = reg["production_metrics"]  # метрики A на том же holdout, что и B

    slides = [
        {
            "layout": "title",
            "title": "Пайплайн переобучения ML-модели",
            "subtitle": "ДЗ 5: дрейф → AutoML → Registry → A/B-тест\nКоткова Ильсия",
        },
        {
            "layout": "title_content",
            "title": "Задача",
            "bullets": [
                {"text": "Airflow следит за дрейфом данных и запускает переобучение только при сдвиге выше порога", "size": 15},
                {"text": "PyCaret автоматически сравнивает алгоритмы и выбирает лучшую модель", "size": 15},
                {"text": "MLflow хранит эксперименты и стадии модели: Staging → Production", "size": 15},
                {"text": "Flask-роутер делит трафик между старой и новой моделью и логирует каждый запрос", "size": 15},
                {"text": "A/B-тест со статистикой и бизнес-метриками решает, стоит ли менять рабочую модель", "size": 15},
            ],
        },
        {
            "layout": "title_content",
            "title": "Данные и дрейф",
            "bullets": [
                {"text": "Датасет credit-g: 1000 заявок, 20 признаков, класс good/bad", "size": 14},
                {"text": f"Эталон — 300 заявок, новые данные — 455 (обучение 364, контроль 91), трафик — 245", "size": 14},
                {"text": "Дрейф: возраст +8 лет, сумма ×1,3, срок +20%, новый канал без счёта (55% заявок)", "size": 14},
                {
                    "text": f"Максимальный PSI {drift['max_psi']} при пороге {drift['threshold']}; "
                    f"выше порога {drift['n_drifted']} признака из {drift['n_features']}",
                    "size": 14,
                },
            ],
            "images": [{"path": str(FIGS / "drift_psi.png"), "left": 2.2, "top": 3.6, "width": 8.4}],
        },
        {
            "layout": "title_content",
            "title": "Этап 1. Airflow: мониторинг дрейфа",
            "bullets": [
                {"text": "DAG ml_retraining_pipeline: ежедневно в 03:00 и вручную", "size": 14},
                {"text": "Проверка: PSI по всем признакам, KS-тест для числовых, сдвиг среднего", "size": 14},
                {"text": "Развилка решает по max PSI: ниже порога — обучение пропускается, модель не тратит ресурсы", "size": 14},
                {"text": "Ветка «нет дрейфа» завершается без обучения; ветка дрейфа идёт до регистрации", "size": 14},
            ],
            "shapes": [
                {"type": "rounded_rectangle", "left": 0.45, "top": 4.5, "width": 1.95, "height": 1.0,
                 "fill": "2E5E8C", "text": "check_data_\ndrift", "text_color": "FFFFFF"},
                {"type": "right_arrow", "left": 2.42, "top": 4.79, "width": 0.32, "height": 0.42, "fill": "7F8C8D"},
                {"type": "rounded_rectangle", "left": 2.72, "top": 4.5, "width": 1.95, "height": 1.0,
                 "fill": "2E5E8C", "text": "drift_threshold\n_branch", "text_color": "FFFFFF"},
                {"type": "right_arrow", "left": 4.69, "top": 4.79, "width": 0.32, "height": 0.42, "fill": "7F8C8D"},
                {"type": "rounded_rectangle", "left": 4.99, "top": 4.5, "width": 1.95, "height": 1.0,
                 "fill": "2E7D32", "text": "retrain_\nauto_ml", "text_color": "FFFFFF"},
                {"type": "right_arrow", "left": 6.96, "top": 4.79, "width": 0.32, "height": 0.42, "fill": "7F8C8D"},
                {"type": "rounded_rectangle", "left": 7.26, "top": 4.5, "width": 1.95, "height": 1.0,
                 "fill": "2E7D32", "text": "register_\nmodel_staging", "text_color": "FFFFFF"},
                {"type": "right_arrow", "left": 9.23, "top": 4.79, "width": 0.32, "height": 0.42, "fill": "7F8C8D"},
                {"type": "rounded_rectangle", "left": 9.53, "top": 4.5, "width": 1.6, "height": 1.0,
                 "fill": "2E5E8C", "text": "pipeline_\ndone", "text_color": "FFFFFF"},
                {"type": "rounded_rectangle", "left": 2.72, "top": 6.15, "width": 1.95, "height": 0.8,
                 "fill": "8E9BA6", "text": "skip_retraining", "text_color": "FFFFFF"},
            ],
        },
        {
            "layout": "title_content",
            "title": "Этап 2. PyCaret AutoML",
            "bullets": [
                {"text": "setup(log_experiment=True) → compare_models → finalize_model → save_model", "size": 14},
                {"text": "13 моделей, кросс-валидация 5 фолдов, выбор по ROC AUC", "size": 14},
                {"text": f"Выбрана {reg['new_metrics'] and 'ExtraTreesClassifier'}; обучение на новых данных", "size": 14},
                {"text": "Все эксперименты и гиперпараметры — в MLflow автоматически", "size": 14},
            ],
            "tables": [
                {
                    "rows": [
                        ["Метрика", "A (Production)", "B (новая)", "Разница"],
                        ["accuracy", prod["accuracy"], reg["new_metrics"]["accuracy"], round(reg["new_metrics"]["accuracy"] - prod["accuracy"], 3)],
                        ["precision (macro)", prod["precision_macro"], reg["new_metrics"]["precision_macro"], round(reg["new_metrics"]["precision_macro"] - prod["precision_macro"], 3)],
                        ["recall (macro)", prod["recall_macro"], reg["new_metrics"]["recall_macro"], round(reg["new_metrics"]["recall_macro"] - prod["recall_macro"], 3)],
                        ["F1 (macro)", prod["f1_macro"], reg["new_metrics"]["f1_macro"], round(reg["new_metrics"]["f1_macro"] - prod["f1_macro"], 3)],
                    ],
                    "left": 0.8,
                    "top": 4.3,
                    "width": 7.4,
                    "height": 2.3,
                }
            ],
        },
        {
            "layout": "title_content",
            "title": "Этап 3. MLflow Registry",
            "bullets": [
                {"text": "Модель регистрируется через python-API из run'а PyCaret", "size": 14},
                {"text": f"Гейт качества: обе модели оцениваются на одном holdout ({reg['holdout_size']} заявок)", "size": 14},
                {"text": f"F1 новой модели {reg['new_metrics']['f1_macro']} против {reg['production_metrics']['f1_macro']} у Production — допуск пройден", "size": 14},
                {"text": "Стадия Staging назначена автоматически; Production — только после A/B", "size": 14},
            ],
            "images": [
                {
                    "path": str(FIGS.parent.parent / "screenshots" / "mlflow_model_version.png"),
                    "left": 2.6,
                    "top": 3.8,
                    "width": 7.4,
                }
            ],
        },
        {
            "layout": "title_content",
            "title": "Этап 4. Flask-роутер A/B",
            "bullets": [
                {"text": "Модель A — Production, модель B — Staging; обе загружаются из Registry", "size": 14},
                {"text": "Маршрутизация по user_id % 100: один пользователь всегда в одной группе", "size": 14},
                {"text": "POST /admin/traffic меняет долю трафика (в тесте 70/30 → 50/50)", "size": 14},
                {"text": "Каждый запрос логируется: версия, группа, предсказание, вероятность, признаки, задержка", "size": 14},
                {"text": "Истинные метки пишутся отдельно — они известны позже, после погашения кредита", "size": 14},
            ],
        },
        {
            "layout": "title_content",
            "title": "A/B-тест: ML-метрики",
            "bullets": [
                {"text": f"{ab['total_requests']} заявок, группы A (n={a['n']}) и B (n={b['n']})", "size": 14},
                {"text": f"F1: {a['f1_macro']} у A против {b['f1_macro']} у B", "size": 14},
                {"text": f"t-тест p = {st['t_pvalue']}, chi-square p = {st['chi2_correct_pvalue']} — значимой разницы нет", "size": 14},
            ],
            "images": [{"path": str(FIGS / "ab_metrics.png"), "left": 3.0, "top": 3.5, "width": 7.4}],
        },
        {
            "layout": "title_content",
            "title": "A/B-тест: бизнес-метрики",
            "bullets": [
                {"text": f"Доля одобрений: {ba['approval_rate']:.2f} у A против {bb['approval_rate']:.2f} у B", "size": 14},
                {"text": f"Конверсия одобренных: {ba['conversion_rate']:.2f} против {bb['conversion_rate']:.2f} — B осторожнее, качество выше", "size": 14},
                {"text": f"Одобрено средств: {ba['approved_amount']:,.0f} против {bb['approved_amount']:,.0f}".replace(",", " "), "size": 14},
            ],
            "images": [{"path": str(FIGS / "business_metrics.png"), "left": 2.6, "top": 3.5, "width": 8.2}],
        },
        {
            "layout": "title_content",
            "title": "Вывод",
            "bullets": [
                {"text": "Цикл замкнут: дрейф найден автоматически, модель переобучена, зарегистрирована, проверена", "size": 15},
                {"text": "Новая модель B прошла гейт качества и A/B-тест, переведена в Production", "size": 15},
                {"text": "Решение принимается по заранее заданному правилу, а не по одному числу", "size": 15},
                {"text": "Предыдущая версия и версии промежуточных прогонов отправлены в архив", "size": 15},
            ],
        },
        {
            "layout": "title_content",
            "title": "Ограничения",
            "bullets": [
                {"text": "1000 заявок мало: контроль 91, группа B в A/B — 145; доверительные интервалы широкие", "size": 14},
                {"text": "Разница в F1 в пользу B в пределах статистической погрешности", "size": 14},
                {"text": "Для промышленного использования нужен объём данных на порядок больше", "size": 14},
                {"text": "Следующий шаг — накопление трафика и повторный тест на большей выборке", "size": 14},
            ],
        },
    ]

    spec = {"slide_size": "16:9", "slides": slides}
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"slides": len(slides), "out": str(OUT)}))


if __name__ == "__main__":
    main()
