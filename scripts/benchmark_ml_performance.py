#!/usr/bin/env python3
"""Дополнительный этап 3: измерение производительности замороженных ML-моделей.

Запуск из корня monitoring_system:
    python scripts/benchmark_ml_performance.py --check
    python scripts/benchmark_ml_performance.py --run

Не переобучает модели, не обращается к test/validation и не изменяет CSV/модели.
Измеряет локальный инференс (не HTTP API) на 24 исходных train-сценариях.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
MODEL_PATH = ROOT / "models" / "baseline_tfidf_lr.joblib"
FEWSHOT_PATH = DOCS / "qwen_few_shot_examples.json"
TRAIN_PATH = DATA / "train.csv"
QWEN_SOURCE = ROOT / "app/ml/qwen_model.py"
LABELS = ("negative", "neutral", "positive")
BRANDS = ("Apple", "Samsung", "Xiaomi", "Huawei")
MODES = ("zero-shot", "few-shot")
SAMPLE_COUNT = 24
WARMUP = 2
BASELINE_REPEATS = 5
OUT_REPORT = DOCS / "ml_performance_current_report.md"
OUT_JSON = DOCS / "ml_performance_current_metrics.json"
OUT_CSV = DOCS / "ml_performance_current_timings.csv"
FIELDS = ["model", "mode", "id", "group_id", "brand", "text_chars", "predicted_sentiment", "latency_ms", "cpu_time_ms", "rss_mib", "mps_allocated_mib", "mps_driver_mib"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "group_id", "brand", "text", "sentiment", "review_method", "split"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В {path} нет полей: {sorted(missing)}")
        return list(reader)


def canonical_csv_sha256(path: Path) -> str:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields:
            raise ValueError(f"Нет заголовка: {path}")
        rows = list(reader)
    payload = [fields, [[row[field] for field in fields] for row in rows]]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_context():
    """Проверить train и модели по паспорту и сохранённым метрикам."""
    passport = json.loads((DOCS / 'dataset_passport.json').read_text(encoding='utf-8'))
    baseline = json.loads((DOCS / 'baseline_val_metrics.json').read_text(encoding='utf-8'))
    repeat = json.loads((DOCS / 'test_repeat_metrics.json').read_text(encoding='utf-8'))
    train_hash = canonical_csv_sha256(TRAIN_PATH)
    if (passport['canonical_sha256']['train.csv'] != train_hash
            or baseline['canonical_input_sha256']['train'] != train_hash
            or repeat['context']['data_sha256']['train'] != train_hash):
        raise ValueError('Train не совпадает с паспортом или метриками')
    ctx = repeat['context']
    model_hash = sha256(MODEL_PATH)
    if model_hash != baseline['model_sha256'] or model_hash != ctx['baseline_model_sha256']:
        raise ValueError('Baseline не совпадает с сохранёнными метриками')
    if sha256(FEWSHOT_PATH) != ctx['few_shot_examples_sha256'] or sha256(QWEN_SOURCE) != ctx['qwen_model_code_sha256']:
        raise ValueError('Код Qwen или примеры отличаются от сохранённых метрик')
    syntax = ast.parse(QWEN_SOURCE.read_text(encoding='utf-8'))
    revisions = [node.value.value for node in syntax.body
                 if isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'MODEL_REVISION'
                 and isinstance(node.value, ast.Constant)]
    if len(revisions) != 1 or revisions[0] != ctx['qwen_revision']:
        raise ValueError('Ревизия Qwen отличается от сохранённых метрик')
    return {'train_canonical_sha256': train_hash, 'qwen_revision': revisions[0],
            'qwen_model': ctx['qwen_model'], 'baseline_model_sha256': model_hash}


def prepare():
    for p in (TRAIN_PATH, MODEL_PATH, FEWSHOT_PATH, QWEN_SOURCE):
        if not p.is_file():
            raise FileNotFoundError(f"Отсутствует: {p}")
    context = verify_context()
    rows = csv_rows(TRAIN_PATH)
    if len(rows) != 840 or len({r["group_id"] for r in rows}) != 168:
        raise ValueError("Неожиданный размер train: требуется 840 сообщений / 168 групп")
    if any(r["split"] != "train" or r["sentiment"] not in LABELS or
           r["brand"] not in BRANDS or not r["text"].strip() for r in rows):
        raise ValueError("Неожиданные значения train")
    examples = json.loads(FEWSHOT_PATH.read_text(encoding="utf-8"))
    if len(examples) != 6 or len({e["group_id"] for e in examples}) != 6:
        raise ValueError("Few-shot должен содержать шесть разных групп")
    train_by_id = {r["id"]: r for r in rows}
    for e in examples:
        source = train_by_id.get(e["id"])
        if source is None or any(source[field] != e[field] for field in ("brand", "text", "sentiment", "group_id")):
            raise ValueError(f"Few-shot пример {e['id']} не подтверждён в train")
        if source["review_method"] != "human_reviewed_seed":
            raise ValueError(f"Few-shot пример {e['id']} не ручной оригинал")
    exclude = {e["group_id"] for e in examples}
    selected = []
    for brand in BRANDS:
        for label in LABELS:
            choices = sorted((r for r in rows if r["brand"] == brand
                              and r["sentiment"] == label
                              and r["review_method"] == "human_reviewed_seed"
                              and r["group_id"] not in exclude), key=lambda r: r["id"])
            if len(choices) < 2:
                raise ValueError(f"Недостаточно оригиналов train для {brand}/{label}")
            selected.extend(choices[:2])
    assert len(selected) == SAMPLE_COUNT and len({r["group_id"] for r in selected}) == SAMPLE_COUNT
    return selected, examples, context


def rss_mib():
    """Текущий RSS процесса; на macOS берём из ps (KB)."""
    try:
        if sys.platform == "linux":
            stat = Path("/proc/self/statm").read_text().split()
            return round(int(stat[1]) * os.sysconf("SC_PAGE_SIZE") / 1048576, 3)
        output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, timeout=3)
        return round(int(output.strip()) / 1024, 3)
    except Exception:
        return None


class RSSSampler:
    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.values = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)

    def _worker(self):
        while not self.stop_event.is_set():
            value = rss_mib()
            if value is not None:
                self.values.append(value)
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def peak(self):
        return max(self.values) if self.values else None


def cpu_time():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def mps_snapshot(torch):
    if not torch.backends.mps.is_available():
        return (None, None)
    def measure(name):
        func = getattr(torch.mps, name, None)
        try:
            return round(func() / 1048576, 3) if callable(func) else None
        except Exception:
            return None
    return measure("current_allocated_memory"), measure("driver_allocated_memory")


def synchronize_mps(torch):
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def timed_call(name, mode, row, predict, torch=None):
    if torch is not None:
        synchronize_mps(torch)
    cpu0 = cpu_time()
    t0 = time.perf_counter()
    answer = predict(row)
    if torch is not None:
        synchronize_mps(torch)
    ms = (time.perf_counter() - t0) * 1000
    cpu_ms = (cpu_time() - cpu0) * 1000
    if answer not in LABELS:
        raise ValueError(f"Модель вернула неизвестный класс: {answer!r}")
    allocated, driver = mps_snapshot(torch) if torch is not None else (None, None)
    return {"model": name, "mode": mode, "id": row["id"], "group_id": row["group_id"],
            "brand": row["brand"], "text_chars": len(row["text"].strip()),
            "predicted_sentiment": str(answer), "latency_ms": round(ms, 5),
            "cpu_time_ms": round(cpu_ms, 5), "rss_mib": rss_mib(),
            "mps_allocated_mib": allocated, "mps_driver_mib": driver}


def percentile(values, pct):
    ordered = sorted(values)
    index = (len(ordered) - 1) * pct
    lo, hi = int(math.floor(index)), int(math.ceil(index))
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def summarize(records):
    times = [r["latency_ms"] for r in records]
    cpus = [r["cpu_time_ms"] for r in records]
    rss = [r["rss_mib"] for r in records if r["rss_mib"] is not None]
    mps_allocated = [r["mps_allocated_mib"] for r in records if r["mps_allocated_mib"] is not None]
    mps_driver = [r["mps_driver_mib"] for r in records if r["mps_driver_mib"] is not None]
    return {
        "n": len(times), "mean_ms": round(statistics.mean(times), 4),
        "median_ms": round(percentile(times, .5), 4),
        "p95_ms": round(percentile(times, .95), 4),
        "min_ms": round(min(times), 4), "max_ms": round(max(times), 4),
        "sequential_inference_per_second": round(1000 * len(times) / sum(times), 4),
        "mean_process_cpu_ms": round(statistics.mean(cpus), 4),
        "peak_sampled_process_rss_mib": max(rss) if rss else None,
        "peak_sampled_mps_allocated_mib": max(mps_allocated) if mps_allocated else None,
        "peak_sampled_mps_driver_mib": max(mps_driver) if mps_driver else None,
    }


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
    except Exception:
        return None


def environment():
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
    except Exception:
        chip = platform.processor() or "не определён"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(), "chip": chip,
        "python": platform.python_version(), "git_commit": git_commit(),
        "sklearn": package_version("scikit-learn"), "joblib": package_version("joblib"),
        "torch": package_version("torch"), "transformers": package_version("transformers"),
        "hashes_sha256": {"train": sha256(TRAIN_PATH), "baseline_joblib": sha256(MODEL_PATH),
                          "few_shot_examples": sha256(FEWSHOT_PATH), "qwen_source": sha256(QWEN_SOURCE)},
    }


def fmt(v, digits=2):
    return "н/д" if v is None else f"{v:.{digits}f}"


def save_outputs(records, stats, meta):
    DOCS.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    data = {"responsible": "ML-инженер", "protocol": "локальный последовательный инференс; warm-up исключён из замеров; только train, без test/val", "environment": meta,
            "protocol_parameters": {"samples": SAMPLE_COUNT, "unique_groups": SAMPLE_COUNT, "warmup_per_model_mode": WARMUP,
                                    "baseline_repeats": BASELINE_REPEATS, "qwen_repeats": 1,
                                    "mps_sync_before_and_after_each_request": True},
            "measured": stats,
            "per_request_csv": str(OUT_CSV.relative_to(ROOT))}
    OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Дополнительный этап 3 — производительность ML-моделей", "",
        "**Исполнитель: ML-инженер.** Локальный бенчмарк, без FastAPI и Streamlit.", "",
        "## Протокол", "",
        "- 24 разных исходных сценария из **train**, по два на каждую комбинацию 4 бренда × 3 класса. Сценарии шести few-shot примеров исключены.",
        "- Baseline: сохранённый `models/baseline_tfidf_lr.joblib`, предсказания по одному сообщению, пять повторов набора; Qwen: исходная `QwenClassifier` (zero-shot и few-shot) с фиксированными примерами из `docs/qwen_few_shot_examples.json`, один проход на режим.",
        "- Две прогревающие операции каждого режима исключены из расчёта задержки. Измерения последовательные, без параллельных запросов.",
        "- Для Qwen измеряется прямой вызов `predict`: оценка уверенности и HTTP API в замер не входят.",
        "- На MPS синхронизация выполнена до и после каждого замера. `latency` включает токенизацию, генерацию, декодирование и валидацию ответа.",
        "- Секунды загрузки моделей и задержки прогретого инференса **не смешиваются**. Повторного обучения и изменений модели нет.",
        "- `train`, `validation`, `test` и зафиксированные оценки качества не изменялись. Точность классификации этим экспериментом не оценивается.", "",
        "## Результаты", "",
        "| Модель и режим | n | Среднее, мс | P50, мс | P95, мс | Последовательно, запросов/с | CPU-время/вызов, мс |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, label in (("baseline", "Baseline"), ("zero-shot", "Qwen Zero-shot"), ("few-shot", "Qwen Few-shot")):
        x = stats[mode]
        lines.append(f"| {label} | {x['n']} | {fmt(x['mean_ms'])} | {fmt(x['median_ms'])} | {fmt(x['p95_ms'])} | {fmt(x['sequential_inference_per_second'])} | {fmt(x['mean_process_cpu_ms'])} |")
    lines += ["", "### Загрузка и память", "",
              "| Этап | Загрузка, с | RSS до, МиБ | RSS после, МиБ | Пиковый RSS по выборке, МиБ |",
              "|---|---:|---:|---:|---:|",
              f"| Baseline | {fmt(stats['startup']['baseline_load_s'])} | {fmt(stats['memory']['rss_before_baseline_mib'])} | {fmt(stats['memory']['rss_after_baseline_mib'])} | {fmt(stats['memory']['sampled_rss_peak_baseline_mib'])} |",
              f"| Qwen (включая импорт и конструктор) | {fmt(stats['startup']['qwen_import_and_load_s'])} | {fmt(stats['memory']['rss_before_qwen_mib'])} | {fmt(stats['memory']['rss_after_qwen_mib'])} | {fmt(stats['memory']['sampled_rss_peak_total_mib'])} |",
              "", f"- Устройство Qwen: **{stats['device']}**.",
              f"- После загрузки Qwen: MPS allocated = **{fmt(stats['memory']['mps_allocated_after_load_mib'])} МиБ**, MPS driver allocated = **{fmt(stats['memory']['mps_driver_after_load_mib'])} МиБ**.",
              f"- Пиковые значения MPS по снимкам после вызовов: allocated = **{fmt(stats['memory']['max_mps_allocated_mib'])} МиБ**, driver = **{fmt(stats['memory']['max_mps_driver_mib'])} МиБ**.",
              "", "## Оговорки и ограничения", "",
              "1. Это замер **локального инференса**, а не API latency/throughput. Производительность FastAPI и многопользовательская нагрузка должны исследоваться **инженером интеграции** отдельно.",
              "2. `запросов/с` рассчитаны для последовательного исполнения как `N / сумму времени инференса`; этот показатель **не** является пропускной способностью сервера при конкурирующих клиентах.",
              "3. Показатели RSS — память процесса, снимки через `ps` на macOS; пиковые значения приблизительны. Apple Silicon использует объединённую память: значения RSS, MPS allocated и MPS driver **нельзя складывать** как независимые компоненты.",
              "4. MPS allocated/driver — счётчики использования памяти PyTorch, **не процент загрузки GPU**; инструментального измерения GPU utilization здесь нет. CPU-время измерено для процесса, а не всего устройства; это не CPU% всей системы.",
              "5. Нагрузка искусственная: 24 сообщения из train, а не случайная выборка реального потока соцсетей. Значения зависят от температуры, фоновых программ, размера текста, устройства и версий библиотек.",
              "6. Измерения Qwen сделаны в одном процессе с baseline и относятся к прогретому состоянию; не являются оценкой отдельного серверного деплоя. Квантование, другие промпты и конкурентные обращения не тестировались.",
              "7. Этот замер измеряет локальный вызов модели. Соответствие порогам REST API следует оценивать по отдельному API-бенчмарку для соответствующей версии системы и платформы.",
              "", "## Воспроизводимость", "",
              f"- Коммит перед запуском: `{meta.get('git_commit')}`.",
              f"- Платформа: `{meta['platform']}`, CPU: `{meta['chip']}`, Python: `{meta['python']}`.",
              f"- Ревизия Qwen: `{meta['verified_context']['qwen_revision']}`.",
              f"- `scikit-learn`: `{meta['sklearn']}`, `torch`: `{meta['torch']}`, `transformers`: `{meta['transformers']}`.",
              f"- Замеры по сообщениям: `{OUT_CSV.relative_to(ROOT)}`.",
              f"- Конфигурация и полные агрегаты: `{OUT_JSON.relative_to(ROOT)}`.",
              "- SHA256 входных артефактов и ID сообщений включены в JSON/CSV. Для строгого повторения замера запускать на том же компьютере без тяжёлой фоновой нагрузки.", ""]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def execute():
    selected, examples, context = prepare()
    print("=== ШАГ 49: ПРОВЕРКА ПРОИЗВОДИТЕЛЬНОСТИ ML ===")
    print(f"Train: 840 сообщений / 168 групп. Бенчмарк: {len(selected)} независимых сценария из train")
    print("По 2 сообщения на каждую пару бренд/класс; пересечений с few-shot примерами: 0")
    print("Baseline, train, Qwen и 6 few-shot примеров сверены с метаданными")
    print("Результаты train/val/test, веса моделей и итоговые метрики не изменяются")
    print("Оценка уверенности Qwen и HTTP API в этом замере не измеряются")
    for pkg in ("joblib", "sklearn", "torch", "transformers"):
        if importlib.util.find_spec(pkg) is None:
            raise ImportError(f"Не установлен пакет {pkg} в текущем .venv")
    return selected, examples, context


def run():
    selected, examples, context = execute()
    existing = [str(p.relative_to(ROOT)) for p in (OUT_REPORT, OUT_JSON, OUT_CSV) if p.exists()]
    if existing:
        raise FileExistsError('Результаты уже существуют, перезапись отменена: ' + ', '.join(existing))
    meta = environment()
    meta['verified_context'] = context
    records = []
    stats = {}
    print("\n=== Baseline: загрузка и прогретый инференс ===", flush=True)
    rss_before_baseline = rss_mib()
    with RSSSampler() as sampler:
        start = time.perf_counter()
        import joblib
        baseline = joblib.load(MODEL_PATH)  # Только доверенная модель проекта!
        baseline_load = time.perf_counter() - start
        rss_after_baseline = rss_mib()
        for row in selected[:WARMUP]:
            baseline.predict([row["text"]])
        for repeat in range(BASELINE_REPEATS):
            for row in selected:
                records.append(timed_call("TF-IDF + Logistic Regression", "baseline", row,
                                          lambda r: str(baseline.predict([r["text"]])[0])))
            print(f"Baseline: повтор {repeat + 1}/{BASELINE_REPEATS}", flush=True)
        rss_candidates = [sampler.peak(), rss_after_baseline, rss_mib()]
        rss_peak_baseline = max(v for v in rss_candidates if v is not None)
    stats["baseline"] = summarize([r for r in records if r["mode"] == "baseline"])

    print("\n=== Qwen: загрузка и прогретый инференс ===", flush=True)
    rss_before_qwen = rss_mib()
    with RSSSampler() as sampler:
        start = time.perf_counter()
        sys.path.insert(0, str(ROOT))
        import app.ml.qwen_model as qwen_module
        qwen_module.EXAMPLES = [(e["brand"], e["text"], e["sentiment"]) for e in examples]
        if len(qwen_module.EXAMPLES) != 6:
            raise ValueError("Некорректный набор few-shot")
        qwen = qwen_module.QwenClassifier()
        qwen_load = time.perf_counter() - start
        torch = qwen_module.torch
        synchronize_mps(torch)
        rss_after_qwen = rss_mib()
        mps_after_load = mps_snapshot(torch)
        for mode in MODES:
            for row in selected[:WARMUP]:
                qwen.predict(row["text"], row["brand"], mode)
                synchronize_mps(torch)
        for idx, row in enumerate(selected, start=1):
            for mode in MODES:
                records.append(timed_call("Qwen2.5-1.5B-Instruct", mode, row,
                                          lambda r, m=mode: qwen.predict(r["text"], r["brand"], m),
                                          torch=torch))
            print(f"Qwen: сообщение {idx:02d}/{len(selected)}", flush=True)
        rss_candidates = [sampler.peak(), rss_after_qwen, rss_mib()] + [r["rss_mib"] for r in records]
        peak_rss_total = max(v for v in rss_candidates if v is not None)
    for mode in MODES:
        stats[mode] = summarize([r for r in records if r["mode"] == mode])
    mps_a = [r["mps_allocated_mib"] for r in records if r["mps_allocated_mib"] is not None]
    mps_d = [r["mps_driver_mib"] for r in records if r["mps_driver_mib"] is not None]
    stats["startup"] = {"baseline_load_s": round(baseline_load, 4),
                        "qwen_import_and_load_s": round(qwen_load, 4)}
    stats["device"] = qwen.device
    stats["memory"] = {"rss_before_baseline_mib": rss_before_baseline,
                       "rss_after_baseline_mib": rss_after_baseline,
                       "sampled_rss_peak_baseline_mib": rss_peak_baseline,
                       "rss_before_qwen_mib": rss_before_qwen,
                       "rss_after_qwen_mib": rss_after_qwen,
                       "sampled_rss_peak_total_mib": peak_rss_total,
                       "mps_allocated_after_load_mib": mps_after_load[0],
                       "mps_driver_after_load_mib": mps_after_load[1],
                       "max_mps_allocated_mib": max(mps_a) if mps_a else None,
                       "max_mps_driver_mib": max(mps_d) if mps_d else None}
    meta["selected_sample_ids"] = [r["id"] for r in selected]
    save_outputs(records, stats, meta)
    print("\n=== ШАГ 49: РЕЗУЛЬТАТЫ ===")
    print(f"Baseline: median={stats['baseline']['median_ms']:.2f} мс; p95={stats['baseline']['p95_ms']:.2f} мс")
    print(f"Qwen Zero-shot: median={stats['zero-shot']['median_ms']:.2f} мс; p95={stats['zero-shot']['p95_ms']:.2f} мс")
    print(f"Qwen Few-shot: median={stats['few-shot']['median_ms']:.2f} мс; p95={stats['few-shot']['p95_ms']:.2f} мс")
    print(f"Загрузка baseline: {baseline_load:.2f} с; загрузка Qwen: {qwen_load:.2f} с; устройство: {qwen.device}")
    print(f"Отчёт: {OUT_REPORT.relative_to(ROOT)}")
    print(f"Метрики: {OUT_JSON.relative_to(ROOT)}")
    print(f"Замеры: {OUT_CSV.relative_to(ROOT)}")
    print("API и оценка уверенности не измерялись. Результаты test не изменены.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Проверить входные артефакты без загрузки модели")
    mode.add_argument("--run", action="store_true", help="Измерить производительность обеих моделей")
    args = parser.parse_args()
    if args.check:
        selected, examples, context = execute()
        print("Проверка успешна. Файлы не создавались.")
        print("Первые ID:", ", ".join(r["id"] for r in selected[:6]))
    else:
        run()
