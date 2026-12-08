# ДЗ 5. Пайплайн переобучения: дрейф → AutoML → Registry → A/B-тест

Полный производственный цикл обновления модели кредитного скоринга:
Airflow замечает дрейф данных, автоматически переобучает модель через
PyCaret, регистрирует её в MLflow, назначает стадию Staging и проверяет
качество на реальном трафике через Flask-роутер с A/B-тестом. По итогам
теста модель переводится в Production.

## Что требовалось

1. Airflow DAG: ежедневная проверка дрейфа (PSI/KS), при PSI выше порога —
   переобучение;
2. PyCaret AutoML: `setup` → `compare_models` → `save_model`, автолог в MLflow;
3. Регистрация модели в MLflow Registry, стадии Staging → Production;
4. Flask-роутер A/B: деление трафика между Production и Staging, логирование
   версии, признаков и предсказания, динамическое изменение доли;
5. Сбор метрик, стат-проверка (t-тест, chi-square), бизнес-метрики и вывод;
6. Оформление: конфиги через `.env`, отчёт, презентация, публичный репозиторий.

## Что сделано

- `dags/retraining_dag.py` — DAG `ml_retraining_pipeline`: задача дрейфа,
  развилка по порогу, переобучение, регистрация. Запуск ежедневно
  в 03:00 и вручную.
- `src/train.py` — PyCaret AutoML на новых данных, лог в MLflow
  (`log_experiment=True`), сохранение модели, метрики на отложенной выборке.
- `src/registry.py` — регистрация версии и решение по качеству: сравнение
  новой модели и текущей Production на одном holdout.
- `app.py` — Flask-роутер `POST /predict`: делит трафик по `user_id`,
  пишет каждый запрос в CSV; `POST /admin/traffic` меняет долю,
  `POST /admin/reload` подхватывает новую версию из Registry.
- `src/simulate_traffic.py` — поток заявок для теста; истинные метки
  пишутся отдельно (в реальности они известны позже).
- `src/ab_analysis.py` — метрики A и B, t-тест, chi-square, бизнес-метрики,
  отчёт и решение.
- `src/promote.py` — перевод Staging → Production по результатам A/B.
- `reports/report.md` — описание процесса и анализ результатов A/B;
  `reports/ДЗ5_отчёт.docx` — тот же отчёт в Word.
- `presentation/ДЗ5_пайплайн.pptx` — презентация со скриншотами и графиками.
- `reports/figures/` — графики PSI и метрик A/B.
- `screenshots/` — скриншоты MLflow (запуски, версии, стадия Production).
- `scripts/make_figures.py`, `scripts/make_deck_spec.py`,
  `scripts/md_to_docx_spec.py` — сборка графиков, презентации и отчёта из
  артефактов прогона.
- `tests/` — проверки детектора дрейфа и анализа A/B.

## Результаты

| Этап | Метрика | Значение |
|---|---|---|
| Дрейф | max PSI | 2.85 (порог 0.2) |
| Дрейф | признаков с PSI > 0.2 | 3 из 20 |
| Модель A (старая) на новых данных | macro F1 | 0.544 |
| Модель B (новая) на контрольной выборке | macro F1 | 0.684 |
| A/B, группа A (n=100) | accuracy / F1 | 0.550 / 0.515 |
| A/B, группа B (n=145) | accuracy / F1 | 0.566 / 0.559 |
| Статистика | t-тест p, chi-square p | 0.811 / 0.913 |
| Итог | стадия модели v3 | Production |

Разница между A и B по F1 в пользу B, значимой деградации нет. Подробный
разбор — в `reports/report.md`.

## Структура репозитория

| Путь | Что это |
|---|---|
| `dags/retraining_dag.py` | Airflow DAG полного цикла |
| `src/data.py` | подготовка данных и имитация дрейфа |
| `src/drift.py` | PSI, KS-тест, отчёт по дрейфу |
| `src/train.py` | PyCaret AutoML + MLflow |
| `src/registry.py` | регистрация и гейт качества |
| `src/simulate_traffic.py` | поток заявок для A/B |
| `src/ab_analysis.py` | статистика и бизнес-метрики |
| `src/promote.py` | перевод в Production |
| `src/bootstrap.py` | стартовая модель A в Production |
| `app.py` | Flask A/B-роутер |
| `docker-compose.yml`, `docker/Dockerfile.airflow` | Airflow в Docker |
| `docker-compose.override.example.yml` | пример настройки сети стенда, если в Docker исчерпан пул подсетей |
| `data/` | исходный датасет и сгенерированные выборки |
| `logs/` | отчёты дрейфа, метрики, логи запросов |
| `reports/` | отчёт и результаты A/B |
| `models/` | сохранённые модели |
| `tests/` | тесты |

## Как воспроизвести

1. Python 3.11 (PyCaret 3.3.2 не поддерживает 3.12+), окружение:
   `python -m venv .venv` и `pip install -r requirements.txt`.
2. Скопировать `.env.example` в `.env` (порог PSI, доля трафика, адрес MLflow).
3. Запустить MLflow:
   `mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root mlflow-artifacts:/ --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000`
4. Данные и стартовая модель: `python -m src.data`, `python -m src.bootstrap`.
5. Airflow: `docker compose up -d --build`, интерфейс на `http://localhost:8081`
   (логин admin / admin), DAG `ml_retraining_pipeline` запускается по кнопке.
   Контейнер обращается к MLflow на хосте через `host.docker.internal:5000`.
   В образе PyCaret и MLflow ставятся от пользователя `airflow`; SQLAlchemy
   не пинится — Airflow 2.10 работает только с веткой 1.4, её ставит сам
   Airflow; для LightGBM добавлен `libgomp1`. Если в Docker исчерпан пул
   подсетей, помогает пример `docker-compose.override.example.yml`.
6. Роутер: `python app.py` (порт 8080), затем `python -m src.simulate_traffic`.
7. Анализ и перевод: `python -m src.ab_analysis`, `python -m src.promote`,
   затем `POST /admin/reload`.

Случайность зафиксирована (`RANDOM_SEED=42`), прогон воспроизводит те же числа.

## Ограничения

Датасет credit-g содержит 1000 заявок — этого мало для устойчивых оценок:
контрольная выборка 91 заявка, в A/B-группе B 145 запросов. Поэтому доверительные
интервалы широкие, а разница между моделями может не быть статистически
значимой даже при заметном F1. Для учебного стенда этого достаточно, для
промышленной системы нужен объём данных на порядок больше.
