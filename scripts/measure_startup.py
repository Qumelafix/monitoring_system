#!/usr/bin/env python3
"""Время готовности API после запуска и память процесса (НФТ-7, НФТ-8).

Из корня репозитория (веса Qwen уже должны быть в кеше Hugging Face):
    python scripts/measure_startup.py [--port 8001]

Для каждого варианта (без Qwen / QWEN_PRELOAD=1) запускает uvicorn, ждёт ответа /health,
через 2 с снимает RSS процесса вместе с дочерними (на Windows python из venv — запускатель,
интерпретатор работает дочерним процессом), затем останавливает сервер.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]


def tree_rss_mib(pid: int) -> float:
    process = psutil.Process(pid)
    members = [process] + process.children(recursive=True)
    return sum(member.memory_info().rss for member in members) / 2**20


def stop(process: subprocess.Popen) -> None:
    for child in psutil.Process(process.pid).children(recursive=True):
        child.terminate()
    process.terminate()
    process.wait(30)


def measure(preload: bool, port: int) -> dict:
    env = dict(os.environ, QWEN_PRELOAD="1" if preload else "0", REQUEST_LOG_PATH="")
    url = f"http://127.0.0.1:{port}"
    start = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.api.main:app", "--port", str(port)],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        while True:
            try:
                health = requests.get(f"{url}/health", timeout=1).json()
                break
            except requests.exceptions.RequestException:
                if process.poll() is not None:
                    raise SystemExit("сервер завершился при запуске")
                time.sleep(0.2)
        ready_s = time.perf_counter() - start
        time.sleep(2)
        requests.post(f"{url}/predict", json={"text": "Отличный телефон", "brand": "Apple", "model": "baseline"}, timeout=30)
        return {
            "qwen_preload": preload,
            "ready_s": round(ready_s, 2),
            "rss_mib": round(tree_rss_mib(process.pid), 1),
            "models": health["models"],
        }
    finally:
        stop(process)


def main() -> None:
    parser = argparse.ArgumentParser(description="Время запуска и память API")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    print(json.dumps([measure(False, args.port), measure(True, args.port)], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
