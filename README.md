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

Набор содержит 1200 сообщений, сгруппированных по 240 сценариям. Разбиение: train — 840, validation — 180, test — 180 сообщений. Варианты одного сценария находятся в одной выборке.

Состав и ограничения данных: `docs/eda_report.md`; сравнение моделей: `docs/final_model_comparison_report.md`. Результаты test получены при повторной оценке: выборка и её ошибки ранее были известны, поэтому оценка не является новой независимой проверкой.

## Структура репозитория

| Путь | Содержимое |
|---|---|
| `app/api/` | REST API на FastAPI: `main.py` (эндпоинты), `schemas.py` (Pydantic-схемы), `model_service.py` (загрузка моделей), `request_log.py` (журнал запросов) |
| `docker/`, `docker-compose.yml` | Образы API и UI, запуск системы одной командой |
| `.github/workflows/ci.yml` | CI: тесты и сборка Docker-образов |
| `app/ui/streamlit_app.py` | Веб-интерфейс Streamlit, обращается к API по HTTP |
| `app/ml/qwen_model.py` | Классификатор Qwen (zero-shot / few-shot) |
| `models/baseline_tfidf_lr.joblib` | Сохранённый baseline (TF-IDF + Logistic Regression) |
| `data/` | Синтетический датасет: `raw/` — черновики, `processed/` — финальные train/val/test |
| `docs/` | Паспорт датасета, EDA, отчёты по моделям, контракт ML-интеграции |
| `scripts/` | Скрипты подготовки данных, обучения, оценки и smoke-теста API |
| `tests/` | Автоматические тесты (`unittest`) |

## Запуск

Все команды выполняются **из корня репозитория**. На Windows (Python 3.12, CPU) и в Docker (Linux, baseline) выполнялись проверки предыдущего состояния проекта. На macOS (Python 3.13, Apple M1 Pro) ранее проверялись API и четыре сценария Streamlit; после переобучения baseline выполнены запросы к API и нагрузочный замер. Полная приёмка интерфейса после переобучения отдельно не повторялась.

### Быстрый старт на Mac (Apple Silicon)

Нужны Python 3.12 или новее (`python3 --version`) и интернет для первой загрузки Qwen (~3 ГБ). Объём необходимой памяти зависит от устройства и режима; актуальные замеры выполнены на Mac с 16 ГиБ RAM и описаны в `docs/ml_performance_current_report.md` и `docs/api_performance_current_report.md`.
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
  `~/.cache/huggingface`; нужен интернет. На Apple Silicon при доступности MPS используется MPS, на других устройствах — CPU. Потребление памяти зависит от платформы и нагрузки; локальные и API-замеры приведены в `docs/ml_performance_current_report.md` и `docs/api_performance_current_report.md`. Исторический замер API на CPU — `docs/api_performance_report.md`.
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
  не откалиброванная как вероятность правильности. Значения confidence в примерах иллюстративны и могут отличаться при выполнении.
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
