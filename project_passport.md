# Паспорт проекта: Credit Risk Scoring ML Lifecycle

## 1. Общие сведения
- **Задача:** предварительный скоринг кредитных заявок - бинарная классификация риска (`0 = low_risk`, `1 = high_risk`).
- **Пользователь:** кредитный риск-аналитик (использует прогноз для маршрутизации рискованных заявок на ручной андеррайтинг).
- **Выбранный вариант реализации:** Путь В (компактная локальная ML-модель на `scikit-learn`, CPU-only, без платных API).
- **Актуальная выпущенная версия:** `v1.0.0`.

## 2. Репозиторий, версии и lineage
- **Репозиторий:** `https://github.com/glxt0312-lgtm/final_project_LCoML_models`
- **Релизный тег / коммит модели `candidate`:** tag `v1.0.0` (обучение и публикация `candidate` зафиксированы на commit `c32ded0`).
- **Окружение:** Python `3.12` (Docker / GitHub Actions CI) и `3.14` (локальная среда WSL2 Ubuntu); зависимости зафиксированы в `requirements.txt` (`scikit-learn`, `mlflow`, `dvc`, `fastapi`, `pydantic`, `pytest`).
- **Данные (DVC):** `openml:credit-g:v1` (1000 строк: 800 `train` / 200 `test`, `stratify=target`, `seed=42`; трекинг в `data/raw/german_credit.csv.dvc`).
  - `raw` SHA-256: `38b6dbf6fb4b0311a3ffc005730f42623128591fb36473ab3c22d270c0467632`
- **Eval-набор:** `eval/eval_cases.jsonl`, версия `v1.0` (18 кейсов из отложенного `test.csv`: 10 `normal`, 4 `edge`, 4 `invalid`), рубрика в `eval/rubric.md`.
  - `eval` SHA-256: `4ed3b7ea93368413e4bd0a87c99fca67a91b960bf39b3f885c09da1c927d663e`
- **Версии модели и признаков:**
  - `baseline`: `feature_version=v1_numeric_only` (3 числовых признака + `StandardScaler` + `LogisticRegression(C=1.0, class_weight=None, random_state=42)`).
  - `candidate`: `feature_version=v2_full_8features_balanced` (3 числовых + 5 категориальных признаков, `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` + `LogisticRegression(C=0.5, class_weight="balanced", random_state=42)`).

## 3. Оценка качества, Quality Gate и разбор ошибок
- **Главная метрика:** `F1-macro` (обоснование: дисбаланс классов 70/30 делает `accuracy` неинформативной).
- **Пороги Quality Gate (установлены до финального сравнения в `eval/rubric.md`):**
  - `test_f1_macro >= 0.65`
  - `test_recall_high_risk >= 0.55`
  - `eval_f1_macro >= 0.70`
  - `invalid_rejected_rate == 1.0`

| Показатель | `baseline` | `candidate` (`v1.0.0`) | Порог |
| :--- | :---: | :---: | :---: |
| `test_accuracy` | 0.7350 | 0.7200 | - |
| `test_f1_macro` | 0.5738 | **0.6997** | $\ge 0.65$ |
| `test_precision_high_risk` | 0.7059 | 0.5227 | - |
| `test_recall_high_risk` | 0.2000 | **0.7667** | $\ge 0.55$ |
| `eval_accuracy` (14 валидных) | 0.5714 | 0.7143 | - |
| `eval_f1_macro` | 0.4750 | **0.7143** | $\ge 0.70$ |
| `invalid_rejected_rate` (4 кейса) | 1.0000 | **1.0000** | $= 1.00$ |
| **Вердикт Quality Gate** | **FAIL** | **PASS** | - |

- **Матрица ошибок `candidate` на `test.csv` (200 заявок):** `TN=98`, `FP=42`, `FN=14`, `TP=46` (`[[98, 42], [14, 46]]`).

### Разбор двух ошибочных случаев `candidate` (`artifacts/reports/candidate_eval_report.json`)
1. **`case_07` (False Negative - пропуск риска, `normal`):**
   - **Факт / прогноз:** `expected_label = 1 (high_risk)`, `predicted_label = 0 (low_risk)`, `high_risk_prob = 0.3679`.
   - **Профиль заявки:** молодой заемщик (`age=23`), `checking_status="0<=X<200"`, `duration=27`, `credit_amount=2520`, `credit_history="critical/other existing credit"`, но `savings_status="500<=X<1000"`, `housing="own"`, `employment="1<=X<4"`.
   - **Причина ошибки:** линейная модель компенсировала риск возраста и длинного срока положительными весами за наличие сбережений (`500<=X<1000`), собственного жилья и категории `critical/other existing credit` (которая в German Credit статистически часто встречается у клиентов с длинной историей, успешно закрывавших прошлые кредиты).
   - **Как улучшить:** добавить взаимодействия признаков (например, `credit_amount / duration` - ежемесячная нагрузка, или нелинейную модель вроде градиентного бустинга) и снизить порог отсечения вероятности `high_risk` (например, с `0.50` до `0.40`).
2. **`case_11` (False Positive - ложная тревога, `edge`):**
   - **Факт / прогноз:** `expected_label = 0 (low_risk)`, `predicted_label = 1 (high_risk)`, `high_risk_prob = 0.6884`.
   - **Профиль заявки:** `checking_status="<0"`, `savings_status="<100"`, `credit_history="no credits/all paid"`, `credit_amount=3104`, `duration=18`, но стабильный стаж `employment="4<=X<7"`, `age=31`, `housing="own"`.
   - **Причина ошибки:** сочетание отрицательного баланса текущего счета (`<0`), малых сбережений (`<100`) и отсутствия кредитной истории дало сильный положительный вклад в класс `high_risk`, дополнительно усиленный `class_weight="balanced"`. Для бизнес-процесса такая ошибка менее критична, чем FN: заявка уходит на ручную проверку андеррайтеру, а не в автоматический отказ.

## 4. MLflow и Registry
- **Experiment:** `credit-risk-scoring` (`MLFLOW_TRACKING_URI=sqlite:///mlflow.db`).
- **Baseline run ID:**
  - Локальный прогон: `0b41499f115f4d6b89b6384375b2705d` (`quality_gate_status=FAIL`, выпуск заблокирован).
  - Прогон в Airflow-контейнере (сохраненный отчет `artifacts/reports/baseline_eval_report.json`): `6c41eefda8be4fb8b0c8e145f4a4a0b9` (`quality_gate_status=FAIL`).
- **Выпущенный Candidate run ID:** `985b1facee12495098d5dadcd5dc6b82` (`git_commit=c32ded0`, `quality_gate_status=PASS`).
- **MLflow Model Registry:** зарегистрирована модель `credit-risk-classifier`, активная версия **`v2`**, алиас **`champion`**, теги `release_version=v1.0.0`, `variant=candidate` (привязана к run `985b1facee12495098d5dadcd5dc6b82`).
- **Логируемые артефакты и trace:** `evaluation/eval_report.json`, `validation/validation_report.json`, `traces/sample_request_log.json`, а также структурированные логи сервиса в `artifacts/reports/sample_service_logs.jsonl`.

## 5. Pipeline и Apache Airflow
- **Шаги пайплайна:** `prepare` → `evaluate` → `validate` → `publish` (`pipeline/prepare.py`, `evaluate.py`, `validate.py`, `publish.py`).
- **Airflow DAG:** `credit_risk_ml_lifecycle` (`dags/credit_risk_lifecycle_dag.py`, запуск в Docker через `docker-compose.airflow.yml`, ручное расписание `schedule=None`).
- **Подтвержденные запуски (`artifacts/reports/airflow_runs.txt`):**
  - Заблокированный запуск (`baseline`): `manual__2026-12-20T12:50:20+00:00` → `state=failed` (`validate` завершился с кодом 1, `publish` перешел в `upstream_failed`, артефакты релиза не созданы).
  - Успешный запуск (`candidate`): `manual__2026-12-20T13:04:39+00:00` → `state=success`.
  - Повторный запуск (`candidate`, проверка идемпотентности): `manual__2026-12-20T13:06:05+00:00` → `state=success` (создан новый MLflow run с явной связью с версией без порчи артефактов и активного релиза).

## 6. Сервис, Docker, тесты и CI
- **FastAPI маршруты (`app/main.py`):**
  - `GET /health` - статус готовности и загруженная версия модели.
  - `GET /version` - полный lineage активной версии (`release_version`, `mlflow_run_id`, `mlflow_model_version`, `git_commit`, `eval_version`, `feature_version`).
  - `POST /predict` - скоринг с Pydantic-валидацией (`extra="forbid"`), возвратом `request_id`, `model_version`, `risk_label`, `risk_class`, `high_risk_probability`, `latency_ms`. Пустое тело → `400`, невалидная схема/инъекция → `422`, превышение `MAX_PAYLOAD_BYTES` → `413` (модель не вызывается).
- **Docker-образы:** `credit-risk-api:v1.0.0` (активный после rollback) и `credit-risk-api:v1.0.1` (`Dockerfile` на базе `python:3.12-slim`).
- **Smoke-test (проверен на работающем контейнере):** `/health` (`200`), `/version` (`200`, `release_version=v1.0.0`), валидный `/predict` (`200`, `high_risk`, `p=0.9138`, `35.5 ms`), SQL-инъекция (`422`), пустой запрос (`400`).
- **Автотесты (`tests/`):** `9 passed` (`test_api.py` + `test_quality_gate.py`, запуск `python -m pytest -v` за ~0.7 s с подменяемым `StubClassifier`).
- **CI (`.github/workflows/ci.yml`):** GitHub Actions запускает `pytest -v`, проверяет `PASS` для `candidate_eval_report.json` и `FAIL` для `baseline_eval_report.json` без GPU, секретов и сетевых вызовов.

## 7. Мониторинг, реакция на деградацию, откат, ресурсы и безопасность
- **Сводка эксплуатации (`artifacts/reports/monitoring_summary.json`, 14 запросов, из них 12 к `/predict`):**
  - Успешные прогнозы (`200`): 6 запросов; клиентские ошибки: 6 (`422`: 4, `400`: 1, `413`: 1 - преднамеренные негативные и security-тесты).
  - Задержка успешного `/predict`: `min=9.368 ms`, `avg=15.813 ms`, `p95=46.28 ms` (холодный первый вызов), установившееся время инференса `~8–10 ms`.
  - Все запросы имеют `request_id`, `model_version`, `status_code`, `payload_bytes`, `latency_ms`.
- **Сигналы деградации и пороги алертинга:**
  - **Оперативные (онлайн):** доля ошибок `5xx > 1%` за 5 минут, `p95 latency > 200 ms`, доля `422 > 10%` (изменение схемы на клиенте), аномальный сдвиг доли прогнозов `high_risk` (выход за коридор `25%–55%` на окне из 200+ заявок).
  - **Отложенные метрики качества (delayed ground truth):** реальный факт дефолта/просрочки (`90+ DPD`) подтверждается через 3–12 месяцев. Истинные метки собираются путем джойна сохраненных `request_id` (с привязкой к `application_id` во внутреннем контуре банка) с витриной платежей. При падении ежемесячного `F1-macro < 0.65` или `Recall(high_risk) < 0.55` запускается разбор дрейфа, переобучение или откат.
- **Процедура отката (Rollback - проверена на `v1.0.1 -> v1.0.0`):**
  1. Выполнить `python -m pipeline.rollback --to-version v1.0.0` (переключает `artifacts/published/active/` и алиас `champion` в MLflow Registry).
  2. Перезапустить контейнер на предыдущем теге образа: `docker rm -f credit-api && docker run -d --name credit-api -p 8000:8000 credit-risk-api:v1.0.0`.
  3. Провести smoke-test `GET /health`, `GET /version` (подтвердить `v1.0.0`) и тестовый `POST /predict`.
- **Ресурсы и стоимость:** стоимость API/облака `0` (локальный CPU-инференс); обучение `~31 ms`, инференс `~9–16 ms` на запрос, размер артефакта модели `< 10 КБ`, лимит размера входного тела `MAX_PAYLOAD_BYTES=4096`.
- **Безопасность и данные:**
  - На этапе `prepare` исключены чувствительные атрибуты датасета (`personal_status`, `foreign_worker`).
  - Строгая Pydantic-схема (`Literal` + диапазоны чисел + `extra="forbid"`) блокирует SQL-инъекции, лишние поля и некорректные значения до вызова модели (подтверждено тестом `test_predict_security_sql_injection_and_extra_field` и smoke-test).
  - В логи не записываются исходные поля заявки и ПДн; `.env` добавлен в `.gitignore`, секреты и ключи в репозитории отсутствуют.