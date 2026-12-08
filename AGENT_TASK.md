# Задание для агента: ДЗ 5 — пайплайн переобучения ML-модели

## Контекст

Учебная работа по курсу машинного обучения (магистратура, инженерия МЛ).
Нужно продемонстрировать работу пайплайна: Airflow замечает дрейф данных,
PyCaret переобучает модель, MLflow регистрирует версию, Flask-роутер
делит трафик, A/B-тест решает о переводе модели в Production.

Проект уже написан и проверен на другой машине: код, данные, конфиги,
Docker-файлы и отчёт готовы. Там не удалось только одно — запустить Airflow
в Docker: Docker Desktop на той машине нестабилен (зависания, ошибки
хранилища образов). Задача этого агента — поднять стенд на своём ПК,
прогнать DAG и вернуть доказательства работы.

Правила оформления сдаваемых текстов (если придётся править): от лица
студентки, женский род («сделала», «проверила»), строгий письменный стиль,
без разговорных оборотов и без каких-либо упоминаний генерации ИИ.

## Требования задания (чек-лист)

1. Airflow DAG запускается раз в сутки и по требованию, проверяет дрейф
   (PSI, KS-тест) и запускает переобучение только при PSI выше порога.
2. PyCaret: setup → compare_models → save_model, автолог в MLflow
   (log_experiment=True), сохранение лучшей модели.
3. Регистрация модели в MLflow Model Registry, стадии Staging → Production.
4. Flask-роутер делит трафик между Production и Staging, логирует версию,
   признаки и предсказание, доля трафика меняется динамически.
5. Сбор метрик, t-тест и chi-square, бизнес-метрики, вывод о переводе.
6. Конфиги через .env, отчёт, презентация, публичный репозиторий.

## Принятые технические решения (не переобсуждать)

- Python 3.11 строго: PyCaret 3.3.2 не поддерживает 3.12 и новее.
- PyCaret 3.3.2 + MLflow 2.17.2 (с MLflow 2.22 PyCaret несовместим:
  падает на `_active_run_stack.copy()`). SQLAlchemy 2.0.43.
- Airflow 2.10.5 (образ apache/airflow:2.10.5-python3.11), LocalExecutor,
  PostgreSQL 15.
- MLflow запускается на хосте отдельно:
  `mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root mlflow-artifacts:/ --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000`
  Контейнер Airflow обращается к нему через `host.docker.internal:5000`.
- Данные: credit-g, 1000 заявок. Разделение: эталон 300, новые 455
  (обучение 364, контроль 91), трафик 245. Дрейф имитируется в `src/data.py`.
- Порог PSI 0.2, доля трафика на B по умолчанию 0.3.

## Ключи (важно)

- Внешние ключи не нужны: все компоненты локальные, интернет требуется
  только для pip и загрузки образов Docker.
- `.env` в архив не включён. Скопировать `.env.example` в `.env`
  (значения по умолчанию рабочие).
- Перед упаковкой ответа просмотреть свои файлы на строки, похожие на
  секреты (ключи доступа, токены) — их быть не должно.

## Состав архива

```
dz5-pipeline/
  AGENT_TASK.md            — этот файл
  README.md                — описание проекта и воспроизведения
  requirements.txt         — пины пакетов
  config.py                — настройки из .env
  app.py                   — Flask A/B-роутер
  docker-compose.yml       — Airflow + PostgreSQL
  docker/Dockerfile.airflow
  .dockerignore, .env.example, .gitignore
  dags/retraining_dag.py   — DAG полного цикла
  src/                     — data, drift, train, registry, promote,
                             simulate_traffic, ab_analysis, bootstrap
  scripts/                 — сборка графиков, презентации, отчёта
  tests/                   — тесты дрейфа и A/B-анализа
  data/                    — исходный датасет и готовые выборки
  logs/                    — артефакты прогона (метрики, логи A/B)
  reports/                 — отчёт, результаты A/B, графики
  presentation/            — презентация
```

## Пошаговый план

### Шаг 1. Окружение

```bash
cd dz5-pipeline
python --version          # нужен 3.11.x
python -m venv .venv
.venv/Scripts/activate    # Windows; на Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Проверка стека: `python -c "import pycaret, mlflow, flask; print(pycaret.__version__, mlflow.__version__)"`.
Ожидается `3.3.2 2.17.2`. Если PyCaret падает на версии Python — остановиться
и сообщить, не пересобирать окружение на 3.12.

### Шаг 2. MLflow на хосте

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root mlflow-artifacts:/ \
  --artifacts-destination ./mlartifacts \
  --host 0.0.0.0 --port 5000
```

Держать в отдельном терминале. Проверка:
`curl http://localhost:5000/api/2.0/mlflow/experiments/search?max_results=1`
должен вернуть JSON.

### Шаг 3. Стартовая модель A

```bash
python -m src.data       # создаёт выборки
python -m src.drift      # отчёт по дрейфу, max PSI должен быть > 0.2
python -m src.bootstrap  # модель A → стадия Production
```

Ожидаемо: в MLflow появляется эксперимент `credit_scoring_baseline`,
в Registry — версия 1 в стадии Production.

### Шаг 4. Airflow в Docker

```bash
docker compose up -d --build
docker compose ps        # дождаться healthy у webserver
```

Веб-интерфейс: `http://localhost:8081`, логин `admin`, пароль `admin`
(или значение `AIRFLOW_ADMIN_PASSWORD` из окружения).
Если образ не собирается — записать полный текст ошибки в SUMMARY.md и
попробовать: `docker compose build --no-cache`; при повторной ошибке
зафиксировать и перейти к шагу 6, если DAG удалось запустить другим способом
(например, без Docker: `pip install apache-airflow==2.10.5` в отдельном venv
на Linux/macOS и `airflow standalone`).

### Шаг 5. Прогон DAG

В интерфейсе: DAG `ml_retraining_pipeline` → Trigger DAG. Дождаться успеха
всех задач (зелёные). Ожидаемая цепочка:
`check_data_drift` → `drift_threshold_branch` → `retrain_auto_ml` →
`register_model_staging` → `pipeline_done`.

Если DAG падает — открыть лог задачи (Task Instance → Logs), сохранить
текст ошибки в `SUMMARY.md`, исправить причину и перезапустить. Не
подменять результат: нужен реальный прогон.

Проверить, что в MLflow появился run эксперимента `credit_scoring_retrain`,
а в Registry — новая версия со стадией Staging.

### Шаг 6. A/B-тест

```bash
python app.py                          # отдельный терминал, порт 8080
curl -X POST http://localhost:8080/admin/traffic -H "Content-Type: application/json" -d "{\"split_b\": 0.5}"
python -m src.simulate_traffic         # 245 заявок
python -m src.ab_analysis              # метрики и решение
python -m src.promote                  # Staging → Production, если тест пройден
curl -X POST http://localhost:8080/admin/reload
```

Результаты: `reports/ab_results.json`, `reports/ab_report.md`.

### Шаг 7. Скриншоты (обязательно)

Сохранить в `screenshots/` (PNG, имена латиницей):

1. `airflow_dag_graph.png` — граф DAG со всеми зелёными задачами;
2. `airflow_run_details.png` — страница удачного запуска (Run);
3. `airflow_task_log.png` — лог задачи `check_data_drift` или `retrain_auto_ml`;
4. `mlflow_runs.png` — список экспериментов/запусков;
5. `mlflow_model_version.png` — версия модели со стадией Production;
6. `flask_predict.png` — ответ `/predict` (можно из браузера или терминала);
7. `ab_results.png` — таблица/файл результатов A/B (или скриншот отчёта).

Скриншоты — главное доказательство. Без них результат не принимается.

## Проверки перед упаковкой

- `python -m pytest tests -q` — все тесты проходят (ожидается 5 passed).
- В `logs/` есть `drift_report.json`, `retrain_metrics.json`,
  `registry_result.json`, `ab_requests.csv` (245+ строк), `promotion.json`.
- В Registry модель в стадии Production — последняя версия.
- Числа в `reports/report.md` совпадают с файлами результатов. Если
  на вашем прогоне числа отличаются (другой seed/версии) — НЕ править
  отчёт под старые числа, а приложить фактические в `SUMMARY.md`
  с пометкой, какие строки отчёта надо обновить.
- Поиск секретов по всем файлам: совпадений нет.

## Чего не делать

- Не публиковать в GitHub и не отправлять преподавателю — это делает
  пользователь после проверки.
- Не подменять результаты и не писать логи руками.
- Не менять пины версий и принятые решения без крайней необходимости;
  если пришлось — описать причину в `SUMMARY.md`.
- Не удалять и не перезаписывать исходные файлы проекта.

## Формат ответа

1. ZIP-архив с ASCII-именем `dz5-airflow-proof.zip`, внутри:
   - `screenshots/` — все PNG из шага 7;
   - `logs/` — фактически полученные файлы прогона;
   - `reports/` — результаты A/B и отчёт;
   - `SUMMARY.md` — что запускалось, окружение (ОС, Docker, Python),
     фактические метрики из артефактов, что не удалось и почему,
     какие строки отчёта нужно обновить.
2. Краткий текст в ответе: получилось ли поднять Airflow, сколько задач
   DAG прошло, какая версия модели в Production, какие ошибки остались.
