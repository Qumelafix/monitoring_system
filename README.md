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

| Путь | Содержимое |
|---|---|
| `app/api/` | REST API на FastAPI: `main.py` (эндпоинты), `schemas.py` (Pydantic-схемы), `model_service.py` (загрузка моделей) |
| `app/ui/streamlit_app.py` | Веб-интерфейс Streamlit, обращается к API по HTTP |
| `app/ml/qwen_model.py` | Классификатор Qwen (zero-shot / few-shot) |
| `models/baseline_tfidf_lr.joblib` | Сохранённый baseline (TF-IDF + Logistic Regression) |
| `data/` | Синтетический датасет: `raw/` — черновики, `processed/` — финальные train/val/test |
| `docs/` | Паспорт датасета, EDA, отчёты по моделям, контракт ML-интеграции |
| `scripts/` | Скрипты подготовки данных, обучения, оценки и smoke-теста API |
| `tests/` | Автоматические тесты (`unittest`) |

## Запуск

Все команды выполняются **из корня репозитория**. Проверено на Python 3.12 (Windows, CPU)
и Python 3.13 (macOS, Apple M1 Pro, MPS).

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
  `~/.cache/huggingface`; нужен интернет и ~4 ГБ свободной памяти. На Apple Silicon используется MPS,
  на остальных устройствах — CPU: ответ Qwen на CPU заметно медленнее (см. раздел «Производительность»).
- Документация API: http://127.0.0.1:8000/docs (Swagger UI), http://127.0.0.1:8000/openapi.json.

### 3. Запуск веб-интерфейса (терминал 2)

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
{"brand": "Huawei", "sentiment": "positive", "model": "qwen", "mode": "few-shot", "confidence": null}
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
- `confidence` — вероятность предсказанного класса по логистической регрессии; есть только у baseline.
  Для Qwen всегда `null`: модель возвращает только метку, уверенность не рассчитывается.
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

### Консольный запуск классификатора Qwen (без API)

```bash
python app/ml/qwen_model.py
```

Внимание: консольный режим использует демонстрационный список `EXAMPLES` из модуля, а не
зафиксированные примеры из `docs/`. Оценённая конфигурация Few-shot доступна через API.
