# Monitoring System

Система мониторинга настроений пользователей в социальных сетях по бренду.

## Технологический стек

- Python
- FastAPI
- Streamlit
- pandas
- scikit-learn
- Transformers
- PyTorch

## Машинное обучение

Основная модель: Qwen2.5-1.5B-Instruct.

Подходы:
- Zero-shot LLM
- Few-shot LLM

Baseline: TF-IDF + Logistic Regression.

## Данные

Синтетические русскоязычные сообщения о брендах:
Apple, Samsung, Xiaomi, Huawei.

## Структура репозитория

### С чего начать

**Главный файл — `app/api/main.py`**: это сервер, через него проходит каждый запрос. Чтобы понять программу,
достаточно прочитать файлы в таком порядке:

| № | Файл | За что отвечает |
|---|---|---|
| 1 | `app/api/main.py` | Точка входа сервера: адреса `/health` и `/predict`, выбор модели, обработка ошибок |
| 2 | `app/api/schemas.py` | Какие поля принимает и возвращает API, проверка ввода |
| 3 | `app/api/model_service.py` | Загружает модели один раз и вызывает нужную |
| 4 | `app/ml/qwen_model.py` | Qwen: промпт, примеры в промпте, генерация ответа |
| 5 | `app/ml/qwen_confidence.py` | Относительная оценка ответа Qwen (не вероятность правильности) |
| 6 | `app/ui/streamlit_app.py` | Точка входа интерфейса: страница в браузере, сама моделей не загружает |
| 7 | `app/api/request_log.py` | Журнал запросов `logs/requests.jsonl` |

### Путь одного запроса

```text
Браузер
  → app/ui/streamlit_app.py          форма: текст, бренд, модель
  → app/api/main.py                  POST /predict; ввод проверяет schemas.py
  → app/api/model_service.py         выбор и загрузка модели
      ├─ baseline → models/baseline_tfidf_lr.joblib
      └─ qwen     → app/ml/qwen_model.py (метка) + app/ml/qwen_confidence.py (оценка)
                    примеры для few-shot: docs/qwen_few_shot_examples.json
  → app/api/main.py                  запись в журнал и ответ JSON
  → app/ui/streamlit_app.py          показ результата
```

### Остальные папки

| Путь | Содержимое |
|---|---|
| `models/` | Обученный baseline (TF-IDF + Logistic Regression). Веса Qwen в репозитории не хранятся, скачиваются с Hugging Face |
| `data/raw/` | Каталог сценариев и черновики датасета |
| `data/processed/` | Финальный датасет `brand_sentiment_final.csv`, его части `train_final.csv`, `val_final.csv`, `test_final.csv` и предсказания моделей |
| `docs/` | Постановка задачи, требования, описание данных, отчёты и метрики |
| `tests/` | Автоматические тесты: API, интерфейс, Qwen |
| `docker/`, `docker-compose.yml` | Образы API и UI, запуск системы одной командой |
| `.github/workflows/ci.yml` | CI: тесты и сборка Docker-образов |

### Скрипты

Для работы программы `scripts/` не нужны: ими готовили данные, обучали и проверяли модели.

| Задача | Файлы в `scripts/` |
|---|---|
| Сценарии и черновики данных | `generate_data_v2.py`, `extend_pilot.py`, `build_scenario_catalog.py`, `add_scenarios_*.py`, `review_scenarios.py`, `generate_1200_draft_v2.py` |
| Проверка и сборка датасета | `audit_draft_1200.py`, `review_generated.py`, `validate_dataset.py`, **`finalize_dataset.py`** (создаёт финальные файлы) |
| Анализ данных | `eda_final.py`, `analyze_data_subgroups.py` |
| Обучение baseline | **`train_baseline.py`** (создаёт файл модели), `run_baseline_hyperparameter_study.py` |
| Оценка моделей | `evaluate_qwen.py`, **`evaluate_final_test.py`** (итог на test), `evaluate_linear_svc.py`, `evaluate_model_subgroups.py`, `evaluate_noise_robustness.py`, `compare_validation_models.py`, `build_final_model_comparison.py`, `analyze_baseline_interpretability.py` |
| Скорость и проверка API | `smoke_api.py`, `benchmark_api.py`, `measure_startup.py`, `benchmark_ml_performance.py` |

## Запуск

Все команды выполняются **из корня репозитория**. Система целиком проверена на Python 3.12 (Windows, CPU)
и в Docker (Linux, baseline). На macOS (Python 3.13, Apple M1 Pro) проверены только сами модели, без API и интерфейса.

### Быстрый старт на Mac (Apple Silicon)

Нужны Python 3.12 или новее (`python3 --version`), около 3,5 ГБ свободной памяти и интернет для первой загрузки Qwen (~3 ГБ).
На Mac с процессором Intel может не найтись подходящая сборка PyTorch.

Терминал 1 — установка и сервер:

```bash
git clone https://github.com/Qumelafix/monitoring_system.git
cd monitoring_system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
QWEN_PRELOAD=1 python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Дождитесь строки `Application startup complete`. Терминал 2 — интерфейс, из той же папки `monitoring_system`:

```bash
source .venv/bin/activate
python -m streamlit run app/ui/streamlit_app.py
```

Откроется http://localhost:8501. Остановка — `Ctrl+C` в обоих терминалах. При повторном запуске
в терминале 1 нужны только `source .venv/bin/activate` и последняя команда.

### 1. Виртуальное окружение и зависимости

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Запуск API (терминал 1)

```bash
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

- Baseline загружается при старте сервера (меньше секунды).
- Qwen загружается **один раз при первом запросе** к ней. Чтобы загрузить её сразу при старте, задайте
  `QWEN_PRELOAD=1` (`QWEN_PRELOAD=1 python -m uvicorn ...` или `$env:QWEN_PRELOAD=1` в PowerShell).
- При первом обращении веса `Qwen/Qwen2.5-1.5B-Instruct` (~3 ГБ) скачиваются с Hugging Face в
  `~/.cache/huggingface`; нужен интернет; процесс API с Qwen занимает ~6,5 ГБ памяти на CPU (float32) и ~3,5 ГБ на MPS (float16). На Apple Silicon используется MPS,
  на остальных устройствах — CPU: ответ Qwen на CPU заметно медленнее (см. `docs/api_performance_report.md`).
- Документация API: http://127.0.0.1:8000/docs (Swagger UI), http://127.0.0.1:8000/openapi.json.

### 3. Запуск веб-интерфейса (терминал 2)

В новом терминале снова активируйте окружение (шаг 1), затем:

```bash
python -m streamlit run app/ui/streamlit_app.py
```

Откроется http://localhost:8501. Интерфейс не загружает модели сам, а отправляет запросы в API.

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `API_URL` | `http://127.0.0.1:8000` | Адрес API для Streamlit |
| `API_TIMEOUT` | `120` | Таймаут запроса из Streamlit, секунд |
| `QWEN_PRELOAD` | не задана | `1` — загрузить Qwen при старте API |
| `LOG_LEVEL` | `INFO` | Уровень логов сервиса |
| `REQUEST_LOG_PATH` | `logs/requests.jsonl` | Журнал запросов JSONL; пустое значение отключает файл |
| `REQUEST_LOG_TEXT` | не задана | `1` — писать в журнал полный текст сообщения |

## REST API

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/health` | Проверка доступности процесса и состояния моделей (`loaded` / `not_loaded` / `error`); модели не загружает |
| `POST` | `/predict` | Тональность одного сообщения |

Параметры `POST /predict`:

| Поле | Значения | Обязательность |
|---|---|---|
| `text` | непустая строка, до 2000 символов | да |
| `brand` | `Apple`, `Samsung`, `Xiaomi`, `Huawei` | да |
| `model` | `baseline`, `qwen` | да |
| `mode` | `zero-shot`, `few-shot` | только для `qwen`; для `baseline` не передаётся |

Пример (Qwen Few-shot):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Часы Huawei держат заряд целую неделю!","brand":"Huawei","model":"qwen","mode":"few-shot"}'
```

```json
{"brand": "Huawei", "sentiment": "positive", "model": "qwen", "mode": "few-shot", "confidence": 0.91}
```

Пример (baseline):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Очень довольна наушниками Samsung!","brand":"Samsung","model":"baseline"}'
```

```json
{"brand": "Samsung", "sentiment": "positive", "model": "baseline", "mode": null, "confidence": 0.6191085154687084}
```

- В Windows (Git Bash, PowerShell) curl может передать кириллицу не в UTF-8 — сервер ответит
  «There was an error parsing the body». Удобнее проверять через Swagger UI (`/docs`) или `scripts/smoke_api.py`.
- `confidence` для baseline — вероятность предсказанного класса по логистической регрессии.
  Для Qwen — относительная оценка сгенерированной метки среди трёх вариантов,
  не откалиброванная как вероятность правильности. Значение 0.91 выше — пример.
- Few-shot использует шесть зафиксированных примеров из `docs/qwen_few_shot_examples.json`
  в исходном порядке (см. `docs/ml_integration_contract.md`).

Коды ответов:

| Код | Когда |
|---|---|
| `200` | Успешная классификация |
| `422` | Невалидный запрос: пустой текст, неизвестный бренд/модель/режим, нет `mode` для qwen, лишние поля, некорректный JSON |
| `500` | Модель не загрузилась или вернула ответ вне меток; подробности только в логе сервера |

### Типовые ошибки

| Симптом | Причина и решение |
|---|---|
| В Streamlit «API недоступен» | API не запущен или другой адрес — запустите uvicorn, проверьте `API_URL` |
| «API не ответил за … с» | Первая загрузка Qwen или медленный CPU — повторите запрос, увеличьте `API_TIMEOUT` |
| `500` «Модель qwen недоступна» | Нет интернета для скачивания весов или не хватает памяти — см. лог сервера |
| `InconsistentVersionWarning` при загрузке baseline | Установлена другая версия scikit-learn — поставьте версию из `requirements.txt` |

## Запуск в Docker

Нужен Docker с Compose v2 (Docker Desktop на Windows/macOS). Из корня репозитория:

```bash
docker compose up --build
```

| Сервис | Адрес | Образ |
|---|---|---|
| `api` | http://localhost:8000/docs | `docker/api.Dockerfile`: Python 3.12, torch CPU, FastAPI, baseline, Qwen |
| `ui` | http://localhost:8501 | `docker/ui.Dockerfile`: только Streamlit и HTTP-клиент |

- `ui` стартует после того, как `api` прошёл healthcheck (`/health`).
- Веса Qwen скачиваются при первом запросе к ней в том `hf-cache` и сохраняются между перезапусками.
  `QWEN_PRELOAD=1 docker compose up` — загрузить Qwen при старте.
- В контейнере Qwen работает на CPU (MPS Apple Silicon в Docker недоступен): ответ медленнее, чем при
  локальном запуске на Mac. Qwen на CPU загружается в float32 и занимает ~6,5 ГБ: выделите Docker не меньше 8 ГБ памяти (настройки Docker Desktop).
- Журнал запросов пишется в `./logs/requests.jsonl` на хосте. На Linux, если каталог создаёт root,
  выполните `mkdir -p logs && chmod 777 logs` перед запуском.
- Остановка: `docker compose down` (кеш весов сохраняется; `docker compose down -v` удалит и его).

## Журнал запросов

API пишет события в формате JSON Lines (`logs/requests.jsonl`, переменная `REQUEST_LOG_PATH`;
пустое значение отключает файл):

```json
{"ts": "2026-12-20T20:10:06.042+00:00", "event": "prediction", "request_id": "6f1588a29292", "brand": "Xiaomi", "model": "baseline", "mode": null, "sentiment": "negative", "confidence": 0.5479046571409611, "inference_ms": 9.48, "text_length": 55, "text_sha256": "4e92d6a6d8f948fc"}
{"ts": "2026-12-20T20:10:06.043+00:00", "event": "http_request", "request_id": "6f1588a29292", "method": "POST", "path": "/predict", "status": 200, "duration_ms": 13.31}
```

- `http_request` — каждый запрос (включая отклонённые с `422`): код ответа и полное время обработки.
- `prediction` — каждое успешное предсказание: модель, режим, метка, уверенность, время инференса.
- Записи связаны `request_id`; он же возвращается в заголовке ответа `X-Request-ID`, время — в `X-Process-Time-Ms`.
- Текст сообщения по умолчанию не сохраняется (только длина и хеш); `REQUEST_LOG_TEXT=1` включает запись текста.
- Анализ: `pandas.read_json("logs/requests.jsonl", lines=True)`.

## Тесты

Быстрые тесты (API проверяется с подменённым ML-сервисом, веса Qwen не скачиваются):

```bash
python -m unittest discover -s tests -v
```

Сквозной smoke-тест на реальном сервере (сначала запустите API):

```bash
python scripts/smoke_api.py              # baseline + Qwen zero-shot/few-shot + невалидные запросы
python scripts/smoke_api.py --skip-qwen  # без Qwen
```

CI (GitHub Actions, `.github/workflows/ci.yml`) на каждый Pull Request и push в `main`: устанавливает зависимости,
запускает тесты, собирает оба Docker-образа, поднимает `docker compose` и проверяет `/health`, `/predict`
и запись журнала.

### Консольный запуск классификатора Qwen (без API)

```bash
python app/ml/qwen_model.py
```

Внимание: консольный режим использует демонстрационный список `EXAMPLES` из модуля, а не
зафиксированные примеры из `docs/`. Оценённая конфигурация Few-shot доступна через API.
