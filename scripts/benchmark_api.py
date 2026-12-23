#!/usr/bin/env python3
"""Нагрузочный замер REST API (дополнительный этап 3 методички).

В отличие от docs/ml_performance_current_report.md (локальный инференс без HTTP), здесь
измеряется ответ работающего сервера: HTTP + валидация + инференс + сериализация.

Порядок запуска (из корня репозитория):
    # терминал 1 — сервер, Qwen загружается при старте
    QWEN_PRELOAD=1 REQUEST_LOG_PATH= python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
    # терминал 2 — замер; PID сервера нужен для замера CPU и памяти
    python scripts/benchmark_api.py --server-pid <PID>

Протокол:
- 24 сообщения из train (по 2 на бренд × класс), сценарии few-shot примеров исключены;
  test и validation не используются, качество не оценивается.
- Прогрев: 2 запроса на сценарий, в статистику не входят.
- Последовательная нагрузка: один клиент, запросы друг за другом.
- Параллельная нагрузка: N потоков-клиентов одновременно, фиксированное число запросов.
- Во время параллельной нагрузки на Qwen параллельно опрашивается /health.
- Ресурсы: RSS и CPU% процесса сервера (psutil), снимок каждые 0,25 с.

Результаты по умолчанию: docs/bench_api_current/api_benchmark_metrics.json и
docs/bench_api_current/api_benchmark_timings.csv; --out-dir позволяет выбрать другой каталог.
Существующие файлы результатов не перезаписываются. Проверка локальных хешей сама
по себе не доказывает версию работающего сервера; сервер следует перезапустить.
"""

from __future__ import annotations

import argparse
import csv
import ast
import hashlib
import json
import platform
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
FEW_SHOT = ROOT / "docs" / "qwen_few_shot_examples.json"
BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = ["positive", "neutral", "negative"]

SCENARIOS = {
    "baseline": {"model": "baseline"},
    "qwen-zero-shot": {"model": "qwen", "mode": "zero-shot"},
    "qwen-few-shot": {"model": "qwen", "mode": "few-shot"},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_csv_sha256(path: Path) -> str:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields:
            raise ValueError(f"Нет заголовка: {path}")
        rows = list(reader)
    payload = [fields, [[row[field] for field in fields] for row in rows]]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_local_context() -> dict:
    """Сверить файлы на диске; не утверждает, что сервер загрузил эти файлы."""
    docs = ROOT / 'docs'
    passport = json.loads((docs / 'dataset_passport.json').read_text(encoding='utf-8'))
    baseline = json.loads((docs / 'baseline_val_metrics.json').read_text(encoding='utf-8'))
    repeat = json.loads((docs / 'test_repeat_metrics.json').read_text(encoding='utf-8'))
    ctx = repeat['context']
    train_hash = canonical_csv_sha256(TRAIN)
    if (train_hash != passport['canonical_sha256']['train.csv']
            or train_hash != baseline['canonical_input_sha256']['train']
            or train_hash != ctx['data_sha256']['train']):
        raise ValueError('Train не совпадает с паспортом или метриками')
    model = ROOT / 'models/baseline_tfidf_lr.joblib'
    qwen = ROOT / 'app/ml/qwen_model.py'
    confidence = ROOT / 'app/ml/qwen_confidence.py'
    if sha256(model) != baseline['model_sha256'] or sha256(model) != ctx['baseline_model_sha256']:
        raise ValueError('Baseline не совпадает с метриками')
    if sha256(qwen) != ctx['qwen_model_code_sha256'] or sha256(FEW_SHOT) != ctx['few_shot_examples_sha256']:
        raise ValueError('Код Qwen или few-shot примеры отличаются от сохранённой оценки')
    tree = ast.parse(qwen.read_text(encoding='utf-8'))
    revisions = [n.value.value for n in tree.body if isinstance(n, ast.Assign)
                 and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id == 'MODEL_REVISION' and isinstance(n.value, ast.Constant)]
    if len(revisions) != 1 or revisions[0] != ctx['qwen_revision']:
        raise ValueError('Ревизия Qwen отличается от оценки')
    with TRAIN.open(encoding='utf-8-sig', newline='') as handle:
        train = {r['id']: r for r in csv.DictReader(handle)}
    examples = json.loads(FEW_SHOT.read_text(encoding='utf-8'))
    if len(examples) != 6 or len({e['group_id'] for e in examples}) != 6:
        raise ValueError('Ожидалось шесть разных few-shot сценариев')
    for e in examples:
        source = train.get(e['id'])
        if source is None or any(source[k] != e[k] for k in ('group_id', 'brand', 'text', 'sentiment')):
            raise ValueError(f"Few-shot пример не совпадает с train: {e['id']}")
    return {'train_canonical_sha256': train_hash, 'baseline_model_sha256': sha256(model),
            'qwen_source_sha256': sha256(qwen), 'qwen_confidence_sha256': sha256(confidence),
            'few_shot_examples_sha256': sha256(FEW_SHOT), 'qwen_revision': revisions[0],
            'note': 'Хеши файлов на диске клиента; состояние уже работающего сервера не подтверждают.'}


def load_messages() -> list[dict]:
    """24 сообщения из train: первые по порядку 2 на каждую пару бренд × класс."""
    excluded = {item["group_id"] for item in json.loads(FEW_SHOT.read_text(encoding="utf-8"))}
    picked: dict[tuple[str, str], list[dict]] = {(b, s): [] for b in BRANDS for s in LABELS}
    with TRAIN.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["brand"], row["sentiment"])
            if row["group_id"] in excluded or key not in picked or len(picked[key]) >= 2:
                continue
            if any(r["group_id"] == row["group_id"] for r in picked[key]):
                continue  # разные сценарии
            picked[key].append({"id": row["id"], "group_id": row["group_id"], "brand": row["brand"], "text": row["text"]})
    messages = [m for key in picked for m in picked[key]]
    if len(messages) != 24 or len({m["group_id"] for m in messages}) != 24:
        raise ValueError("Ожидалось 24 сообщения из разных сценариев train")
    return messages


class ResourceSampler:
    """Фоновый снимок RSS и CPU% процесса сервера."""

    def __init__(self, pid: int | None, interval: float = 0.25) -> None:
        self.process = psutil.Process(pid) if pid else None
        self.interval = interval
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "ResourceSampler":
        if self.process:
            self.process.cpu_percent(None)
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                rss = self.process.memory_info().rss / 2**20
                cpu = self.process.cpu_percent(None)
            except psutil.Error:
                return
            self.samples.append((rss, cpu))

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()

    def summary(self) -> dict:
        if not self.samples:
            return {}
        rss = [s[0] for s in self.samples]
        cpu = [s[1] for s in self.samples]
        return {
            "rss_mib_mean": round(statistics.fmean(rss), 1),
            "rss_mib_peak": round(max(rss), 1),
            "cpu_percent_mean": round(statistics.fmean(cpu), 1),
            "cpu_percent_peak": round(max(cpu), 1),
            "samples": len(self.samples),
        }


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def stats(latencies: list[float]) -> dict:
    return {
        "n": len(latencies),
        "mean_ms": round(statistics.fmean(latencies), 2),
        "p50_ms": round(percentile(latencies, 0.50), 2),
        "p95_ms": round(percentile(latencies, 0.95), 2),
        "max_ms": round(max(latencies), 2),
    }


def send(session: requests.Session, url: str, payload: dict, timeout: float) -> dict:
    start = time.perf_counter()
    try:
        response = session.post(f"{url}/predict", json=payload, timeout=timeout)
        body = response.json() if response.status_code == 200 else {}
        if not isinstance(body, dict):
            body = {}
        confidence = body.get("confidence")
        ok = (response.status_code == 200 and body.get("sentiment") in LABELS
              and body.get("model") == payload["model"] and body.get("brand") == payload["brand"]
              and body.get("mode") == payload.get("mode")
              and isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
              and 0 <= confidence <= 1)
        status = response.status_code
        server_ms = response.headers.get("X-Process-Time-Ms")
    except (requests.exceptions.RequestException, ValueError, TypeError) as exc:
        ok, status, server_ms = False, exc.__class__.__name__, None
    return {
        "latency_ms": (time.perf_counter() - start) * 1000,
        "ok": ok,
        "status": status,
        "server_ms": float(server_ms) if server_ms else None,
    }


def run_phase(url, scenario, messages, total, concurrency, timeout, pid, probe_health=False):
    payloads = [
        {"text": m["text"], "brand": m["brand"], **SCENARIOS[scenario]}
        for m in (messages * (total // len(messages) + 1))[:total]
    ]
    health_latencies: list[float] = []
    stop_probe = threading.Event()

    def probe() -> None:
        with requests.Session() as s:
            while not stop_probe.wait(0.5):
                start = time.perf_counter()
                try:
                    s.get(f"{url}/health", timeout=10)
                    health_latencies.append((time.perf_counter() - start) * 1000)
                except requests.exceptions.RequestException:
                    health_latencies.append(float("inf"))

    sessions = threading.local()

    def worker(payload: dict) -> dict:
        if not hasattr(sessions, "s"):
            sessions.s = requests.Session()
        return send(sessions.s, url, payload, timeout)

    prober = threading.Thread(target=probe, daemon=True) if probe_health else None
    with ResourceSampler(pid) as sampler:
        if prober:
            prober.start()
        wall_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(worker, payloads))
        wall_s = time.perf_counter() - wall_start
        stop_probe.set()
        if prober:
            prober.join()

    ok = [r for r in results if r["ok"]]
    phase = {
        "scenario": scenario,
        "concurrency": concurrency,
        "requests": total,
        "errors": total - len(ok),
        "error_rate": round((total - len(ok)) / total, 4),
        "wall_s": round(wall_s, 3),
        "throughput_rps": round(len(ok) / wall_s, 3),
        "latency": stats([r["latency_ms"] for r in ok]) if ok else {},
        "resources": sampler.summary(),
    }
    server = [r["server_ms"] for r in ok if r["server_ms"] is not None]
    if server:
        phase["server_processing"] = stats(server)
    if probe_health and health_latencies:
        phase["health_during_load"] = stats(health_latencies)
    return phase, results


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Нагрузочный замер REST API")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--server-pid", type=int, help="PID процесса uvicorn для замера CPU/RAM")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--baseline-requests", type=int, default=240)
    parser.add_argument("--qwen-requests", type=int, default=24)
    parser.add_argument("--baseline-concurrency", default="1,4,8,16")
    parser.add_argument("--qwen-concurrency", default="1,4")
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--only", help="выполнить только эти сценарии через запятую, напр. qwen-few-shot")
    parser.add_argument("--out-dir", default=str(ROOT / "docs" / "bench_api_current"))
    args = parser.parse_args()
    url = args.url.rstrip("/")
    out = Path(args.out_dir)
    output_paths = (out / 'api_benchmark_metrics.json', out / 'api_benchmark_timings.csv')
    if any(p.exists() for p in output_paths):
        raise SystemExit('Результат уже существует; выберите другой --out-dir, перезаписи не будет')
    local_context = verify_local_context()
    print('Локальные данные и модели сверены. Перезапустите сервер из этой версии перед замером.')

    health = requests.get(f"{url}/health", timeout=10).json()
    if not args.skip_qwen and health["models"].get("qwen") != "loaded":
        print("Qwen ещё не загружена: запустите сервер с QWEN_PRELOAD=1 (загрузка не должна попадать в замер).")
        return 2

    messages = load_messages()
    plan = [("baseline", args.baseline_requests, int(c)) for c in args.baseline_concurrency.split(",")]
    if not args.skip_qwen:
        for scenario in ("qwen-zero-shot", "qwen-few-shot"):
            plan += [(scenario, args.qwen_requests, int(c)) for c in args.qwen_concurrency.split(",")]

    if args.only:
        wanted = set(args.only.split(","))
        plan = [p for p in plan if p[0] in wanted]

    if not plan:
        raise SystemExit("Нет выбранных сценариев: проверьте --only и --skip-qwen")

    with requests.Session() as session:
        for scenario in {p[0] for p in plan}:
            for message in messages[:2]:
                send(session, url, {"text": message["text"], "brand": message["brand"], **SCENARIOS[scenario]}, args.timeout)

    phases, rows = [], []
    for scenario, total, concurrency in plan:
        is_qwen = scenario.startswith("qwen")
        phase, results = run_phase(
            url, scenario, messages, total, concurrency, args.timeout, args.server_pid,
            probe_health=is_qwen and concurrency > 1,
        )
        phases.append(phase)
        lat = phase["latency"]
        print(
            f"{datetime.now():%H:%M:%S} {scenario:15} c={concurrency:<3} n={total:<4} err={phase['errors']} "
            f"p50={lat.get('p50_ms')} p95={lat.get('p95_ms')} мс  {phase['throughput_rps']} rps  "
            f"{phase['resources']}",
            flush=True,
        )
        rows += [{"scenario": scenario, "concurrency": concurrency, **r} for r in results]

    with ResourceSampler(args.server_pid) as idle:
        time.sleep(2)

    out.mkdir(parents=True, exist_ok=True)
    metrics = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "local_context": local_context,
        "server_files_verified": False,
        "url": url,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_count": psutil.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        "server_workers": 1,
        "health_before": health,
        "message_ids": [m["id"] for m in messages],
        "warmup_requests_per_scenario": 2,
        "idle_after": idle.summary(),
        "phases": phases,
    }
    (out / "api_benchmark_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "api_benchmark_timings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scenario", "concurrency", "latency_ms", "server_ms", "ok", "status"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "latency_ms": round(row["latency_ms"], 2)})
    print(f"\nСохранено: {out / 'api_benchmark_metrics.json'}, {out / 'api_benchmark_timings.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
