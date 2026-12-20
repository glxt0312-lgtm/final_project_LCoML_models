# Credit Risk Scoring - сквозной жизненный цикл ML-модели

Учебный сквозной MLOps-проект: предварительный скоринг кредитных заявок с полным жизненным циклом модели - от версионирования данных (DVC) и трекинга экспериментов (MLflow) до оркестрации (Apache Airflow), контейнеризованного сервиса (FastAPI + Docker), автотестов, Quality Gate в GitHub Actions, мониторинга и отката версий.

## Задача, пользователь и путь реализации
- **Задача:** бинарная классификация кредитного риска по 8 бизнес-признакам заявки ('0 = low_risk' / предварительное одобрение, '1 = high_risk' / направление на ручную проверку андеррайтера).
- **Пользователь:** кредитный риск-аналитик.
- **Выбранный путь:** **Путь В - компактная локальная ML-модель** ('scikit-learn', 'LogisticRegression' + 'ColumnTransformer'). Не требует GPU, платных API и облачных серверов; выполняется целиком локально и бесплатно.

## Архитектура

```text
OpenML (credit-g v1) / DVC (.dvc)
        │
        ▼
[1. prepare]   -> data/processed/{train,test}.csv + data_manifest.json (SHA-256)
        │
        ▼
[2. evaluate]  -> обучение (baseline / candidate), оценка на test + eval/eval_cases.jsonl (v1.0),
        │         логирование в MLflow (параметры, метрики, артефакты, модель, sample_request_log)
        ▼
[3. validate]  -> Quality Gate (пороги F1-macro, Recall high_risk, invalid_rejected_rate)
        │         ├── FAIL -> блокировка выпуска (exit code 1)
        │         └── PASS
        ▼
[4. publish]   -> MLflow Model Registry (alias: champion) + artifacts/published/{releases/<ver>,active}/
        │
        ▼
FastAPI + Docker (/health, /version, /predict) -> JSON-логи (request_id, latency, version)
        │
        ▼
[rollback]     -> переключение active + MLflow alias champion + Docker tag на предыдущую версию
```


## Технические требования
1. ОС: Linux / macOS / Windows 11 с WSL2 (Ubuntu).
2. Python: 3.12+ (проект тестировался на Python 3.12 в Docker/CI и Python 3.14 в локальном WSL2).
3. Ресурсы: CPU-only, от 4 ГБ ОЗУ (для одновременной работы Docker Desktop + Airflow рекомендуется 8 ГБ; компоненты допускается проверять последовательно).
4. Инструменты: Git, Docker Desktop / Docker Engine с Compose.

## Установка

git clone [https://github.com/glxt0312-lgtm/final_project_LCoML_models.git](https://github.com/glxt0312-lgtm/final_project_LCoML_models.git)
cd final_project_LCoML_models

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env

## Получение данных (DVC и воспроизводимость)

Подготовка данных (train/test split 80/20, seed=42, исключение чувствительных атрибутов)
python -m pipeline.prepare

(Опционально) если подключен настроенный DVC remote:
dvc pull

## Запуск пайплайна, eval и MLflow

### 1. Baseline (ожидаемо блокируется Quality Gate -> exit code 1)
python -m pipeline.evaluate --variant baseline
python -m pipeline.validate --variant baseline
python -m pipeline.publish --variant baseline --release-version v0.1.0

### 2. Candidate (проходит Quality Gate -> регистрация в MLflow Registry и выпуск v1.0.0)
python -m pipeline.evaluate --variant candidate
python -m pipeline.validate --variant candidate
python -m pipeline.publish --variant candidate --release-version v1.0.0

### 3. Просмотр экспериментов и Model Registry в MLflow UI ([http://127.0.0.1:5000](http://127.0.0.1:5000))
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Сравнение версий на одном eval-наборе (v1.0) и test.csv

| Метрика | Порог Gate | baseline (v1_numeric_only) | candidate (v2_full_8features_balanced) |
| :--- | :---: | :---: | :---: |
| 'test_accuracy' | - | 0.7350 | 0.7200 |
| 'test_f1_macro' | $\ge 0.65$ | 0.5738 (FAIL) | 0.6997 (PASS) |
| 'test_recall_high_risk' |$\ge 0.55$ | 0.2000 (FAIL) | 0.7667 (PASS) |
| 'eval_f1_macro (14 валидных кейсов)' | $\ge 0.70$ | 0.4750 (FAIL) | 0.7143 (PASS) |
| 'invalid_rejected_rate (4 кейса)' | $= 1.00$ | 1.0000 (PASS) | 1.0000 (PASS) |
| Итог Quality Gate | - | FAIL (заблокирован) | PASS (выпущен v1.0.0) |

## Запуск Apache Airflow (Docker Compose)

export AIRFLOW_UID=$(id -u)
docker compose -f docker-compose.airflow.yml up -d --build

### Получить пароль администратора (UI: http://localhost:8080, логин: admin)
docker exec credit-risk-airflow cat /opt/airflow/standalone_admin_password.txt

В Airflow UI включите DAG credit_risk_ml_lifecycle и запустите Trigger DAG w/ config:
1. variant=baseline, release_version=v0.1.0 - шаг validate падает (failed), publish блокируется (upstream_failed).
2. variant=candidate, release_version=v1.0.0 - все 4 шага завершаются успешно (success), повторный запуск идемпотентен.

## Остановка контейнера Airflow:
docker compose -f docker-compose.airflow.yml down

## Запуск FastAPI-сервиса и Docker-образа
Локально (после выполнения publish):
uvicorn app.main:app --host 0.0.0.0 --port 8000
В Docker:   
docker build -t credit-risk-api:v1.0.0 .
docker run -d --name credit-api -p 8000:8000 credit-risk-api:v1.0.0

## Примеры API-запросов (Smoke-test)

### Проверка состояния и версии модели
curl -s http://localhost:8000/health
curl -s http://localhost:8000/version

### Успешный прогноз
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"checking_status":"<0","duration":36,"credit_history":"existing paid","credit_amount":6500,"savings_status":"<100","employment":"<1","age":24,"housing":"rent"}'

### Тест безопасности: SQL-инъекция / недопустимая категория -> HTTP 422 (модель не вызывается)
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"checking_status":"'\''; DROP TABLE users; --","duration":12,"credit_history":"existing paid","credit_amount":1500,"savings_status":"<100","employment":"1<=X<4","age":30,"housing":"own"}'

### Пустой запрос -> HTTP 400 (модель не вызывается)
curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d ""


## Откат версии (Rollback)

1. Откат активного артефакта и алиаса champion в MLflow Registry
python -m pipeline.rollback --to-version v1.0.0
2. Переключение Docker-контейнера на предыдущий тег образа и smoke-test
docker rm -f credit-api
docker run -d --name credit-api -p 8000:8000 credit-risk-api:v1.0.0
curl -s http://localhost:8000/version

## Тесты, CI и мониторинг

### Автотесты API, безопасности, целостности eval-набора и Quality Gate
python -m pytest -v

### Автономная проверка Quality Gate (как в CI, без MLflow и обучения)
python -m pipeline.validate --report artifacts/reports/candidate_eval_report.json --no-mlflow

### Генерация сводки по логам, латентности и кодам ответа
python -m pipeline.monitor_summary

### CI: 
.github/workflows/ci.yml автоматически запускает pytest и проверку Quality Gate (candidate → PASS, baseline → FAIL) на каждый push и pull_request без GPU, секретов и скачивания датасета.

### Логи: 
каждый запрос логируется в формате JSON (stdout и LOG_FILE) с полями timestamp_utc, request_id, method, path, status_code, model_version, payload_bytes, latency_ms и (для /predict) risk_label, high_risk_probability, inference_ms. Входные сырые поля заявки в логи не пишутся.

## Типичные сбои и решения
 - ImportError: DLL load failed ... Политика управления приложениями (Windows 11): Smart App Control блокирует нативные .pyd библиотеки scikit-learn. Решение - запускать проект в WSL2 (Ubuntu) или отключить Smart App Control.

 - Медленная загрузка openml.org в WSL2: fetch_openml автоматически повторяет попытку (обычно завершается за 1–3 минуты), после чего data/raw/german_credit.csv кэшируется локально и повторно не скачивается.

 - FileNotFoundError: artifacts/published/active/model.joblib при старте сервиса или docker build: сначала выполните python -m pipeline.prepare, evaluate --variant candidate, validate --variant candidate и publish --variant candidate --release-version v1.0.0.

 - Конфликт имени контейнера credit-api: удалите старый контейнер командой docker rm -f credit-api.

