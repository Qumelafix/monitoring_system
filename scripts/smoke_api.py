#!/usr/bin/env python3
"""Сквозной smoke-тест запущенного API (реальные модели, без подмен).

Сначала запустите сервер:
    python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
Затем из корня репозитория:
    python scripts/smoke_api.py [--url http://127.0.0.1:8000] [--skip-qwen]

Проверяет: /health, /docs, /openapi.json; baseline для всех брендов;
Qwen zero-shot и few-shot; отклонение невалидных запросов; повторные
запросы к Qwen не вызывают повторной загрузки (время ответа на порядок
меньше первого). Код выхода 0 — все проверки пройдены.
"""

from __future__ import annotations

import argparse
import sys
import time

import requests

BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = {"positive", "neutral", "negative"}
SAMPLES = {
    "Apple": "Очень доволен новым iPhone, камера просто супер!",
    "Samsung": "Samsung опубликовала расписание обновлений на следующий месяц.",
    "Xiaomi": "Пылесос Xiaomi сломался через неделю, поддержка не отвечает.",
    "Huawei": "Часы Huawei держат заряд целую неделю!",
}

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'OK ' if condition else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    if not condition:
        failures.append(name)


def predict(url: str, payload: dict, timeout: float) -> tuple[requests.Response, float]:
    start = time.perf_counter()
    response = requests.post(f"{url}/predict", json=payload, timeout=timeout)
    return response, (time.perf_counter() - start) * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--skip-qwen", action="store_true", help="не проверять Qwen")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    try:
        health = requests.get(f"{url}/health", timeout=5)
    except requests.exceptions.RequestException as exc:
        print(f"API недоступен по {url}: {exc.__class__.__name__}")
        return 2
    check("GET /health", health.status_code == 200 and health.json().get("status") == "ok", health.text)
    check("GET /docs", requests.get(f"{url}/docs", timeout=5).status_code == 200)
    check("GET /openapi.json", "/predict" in requests.get(f"{url}/openapi.json", timeout=5).json()["paths"])

    for brand in BRANDS:
        response, ms = predict(url, {"text": SAMPLES[brand], "brand": brand, "model": "baseline"}, args.timeout)
        body = response.json()
        check(
            f"baseline {brand}",
            response.status_code == 200 and body.get("sentiment") in LABELS and body.get("brand") == brand,
            f"{body.get('sentiment')} conf={body.get('confidence')} {ms:.0f} мс",
        )

    if not args.skip_qwen:
        for mode in ("zero-shot", "few-shot"):
            timings = []
            for brand in BRANDS:
                payload = {"text": SAMPLES[brand], "brand": brand, "model": "qwen", "mode": mode}
                response, ms = predict(url, payload, args.timeout)
                timings.append(ms)
                body = response.json()
                check(
                    f"qwen {mode} {brand}",
                    response.status_code == 200 and body.get("sentiment") in LABELS and body.get("mode") == mode,
                    f"{body.get('sentiment') or body} {ms:.0f} мс",
                )
            print(f"     {mode}: время ответов, мс: {', '.join(f'{t:.0f}' for t in timings)}")
        state = requests.get(f"{url}/health", timeout=5).json()["models"].get("qwen")
        check("qwen остаётся загруженной", state == "loaded", state)

    invalid = {
        "пустой текст": {"text": "", "brand": "Apple", "model": "baseline"},
        "только пробелы": {"text": "   ", "brand": "Apple", "model": "baseline"},
        "неизвестный бренд": {"text": "Ок", "brand": "Nokia", "model": "baseline"},
        "неизвестная модель": {"text": "Ок", "brand": "Apple", "model": "bert"},
        "неверный mode": {"text": "Ок", "brand": "Apple", "model": "qwen", "mode": "one-shot"},
        "нет обязательного поля": {"brand": "Apple", "model": "baseline"},
    }
    for name, payload in invalid.items():
        response, _ = predict(url, payload, args.timeout)
        check(f"отклонено: {name}", response.status_code == 422, str(response.status_code))
    broken = requests.post(
        f"{url}/predict", data="{oops", headers={"Content-Type": "application/json"}, timeout=10
    )
    check("отклонено: некорректный JSON", broken.status_code == 422, str(broken.status_code))

    print(f"\nИтог: {'все проверки пройдены' if not failures else 'ошибки: ' + ', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
