"""Streamlit-интерфейс анализа тональности.

Обращается к системе только через REST API (FastAPI), модели здесь не загружаются.

Запуск из корня репозитория:
    python -m streamlit run app/ui/streamlit_app.py

Переменные окружения:
    API_URL      — адрес API (по умолчанию http://127.0.0.1:8000);
    API_TIMEOUT  — таймаут запроса, секунд (по умолчанию 120: первая загрузка
                   Qwen и генерация на CPU могут быть долгими).
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_TIMEOUT = float(os.getenv("API_TIMEOUT", "120"))

BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
MODELS = {
    "Baseline (TF-IDF + Logistic Regression)": "baseline",
    "Qwen2.5-1.5B-Instruct": "qwen",
}
MODES = {"Zero-shot": "zero-shot", "Few-shot (6 примеров)": "few-shot"}
SENTIMENT_VIEW = {
    "positive": ("Позитивная", "😊", st.success),
    "neutral": ("Нейтральная", "😐", st.info),
    "negative": ("Негативная", "😠", st.error),
}


def call_api(payload: dict) -> tuple[dict | None, str | None]:
    """Отправляет запрос в API. Возвращает (ответ, текст ошибки)."""
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=API_TIMEOUT)
    except requests.exceptions.Timeout:
        return None, f"API не ответил за {API_TIMEOUT:.0f} с. Первая загрузка Qwen может быть долгой — повторите запрос."
    except requests.exceptions.ConnectionError:
        return None, f"API недоступен по адресу {API_URL}. Проверьте, что сервер запущен."
    except requests.exceptions.RequestException:
        return None, "Не удалось выполнить запрос к API."

    if response.status_code == 200:
        try:
            return response.json(), None
        except ValueError:
            return None, "API вернул некорректный ответ."
    return None, describe_error(response)


def describe_error(response: requests.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if response.status_code == 422 and isinstance(detail, list):
        messages = [str(item.get("msg", "")).removeprefix("Value error, ") for item in detail]
        return "Запрос отклонён: " + "; ".join(m for m in messages if m)
    if isinstance(detail, str):
        return f"Ошибка API ({response.status_code}): {detail}"
    return f"Ошибка API ({response.status_code})."


def api_health() -> dict | None:
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.json() if response.ok else None
    except (requests.exceptions.RequestException, ValueError):
        return None


def main() -> None:
    st.set_page_config(page_title="Тональность сообщений о брендах", page_icon="📊")
    st.title("Мониторинг тональности сообщений о брендах")
    st.caption("Введите русскоязычное сообщение, выберите бренд и модель — система определит тональность.")

    with st.sidebar:
        st.subheader("Состояние API")
        st.code(API_URL, language=None)
        health = api_health()
        if health is None:
            st.error("API недоступен")
        else:
            st.success("API работает")
            for name, state in health.get("models", {}).items():
                st.write(f"{name}: `{state}`")

    # Без st.form: выбор модели сразу перерисовывает страницу, и выбор режима
    # появляется только для Qwen.
    text = st.text_area("Сообщение", height=120, placeholder="Например: Часы Huawei держат заряд целую неделю!")
    brand = st.selectbox("Бренд", BRANDS)
    model = MODELS[st.radio("Классификатор", list(MODELS), horizontal=True)]
    mode = None
    if model == "qwen":
        mode = MODES[st.radio("Режим Qwen", list(MODES), horizontal=True)]

    if not st.button("Определить тональность", type="primary"):
        return

    if not text.strip():
        st.warning("Введите текст сообщения — пустое сообщение не анализируется.")
        return

    payload = {"text": text, "brand": brand, "model": model}
    if mode:
        payload["mode"] = mode

    with st.spinner("Анализируем…"):
        result, error = call_api(payload)

    if error:
        st.error(error)
        return

    title, icon, show = SENTIMENT_VIEW.get(result["sentiment"], (result["sentiment"], "", st.info))
    show(f"{icon} Тональность по отношению к {result['brand']}: **{title}** (`{result['sentiment']}`)")

    confidence = result.get("confidence")
    if confidence is not None:
        if model == "qwen":
            st.metric("Оценка ответа Qwen", f"{confidence:.2%}")
            st.progress(confidence)
            st.caption(
                "Относительная оценка среди трёх меток, не откалибрована. "
                "Она не является проверенной вероятностью правильности ответа."
            )
        else:
            st.metric("Уверенность модели", f"{confidence:.0%}")
            st.progress(confidence)
            st.caption("Вероятность предсказанного класса по логистической регрессии (baseline).")
    else:
        st.caption("Оценка уверенности для этого ответа недоступна.")

    with st.expander("Ответ API (JSON)"):
        st.json(result)


main()
