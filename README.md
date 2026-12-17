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

## Запуск

### 1. Создание виртуального окружения

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Установка зависимостей

```bash
python -m pip install -r requirements.txt
```

### 3. Запуск классификатора

```bash
python app/ml/qwen_model.py
```

После загрузки модели необходимо указать бренд,
текст сообщения и режим классификации:
`zero-shot` или `few-shot`.

При первом запуске веса модели загружаются
с Hugging Face.

### 4. Запуск автоматизированных тестов

```bash
python -m unittest discover -s tests -v
```

На текущем этапе реализовано 6 модульных тестов.

