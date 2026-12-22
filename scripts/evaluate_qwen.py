#!/usr/bin/env python3
"""Оценка существующей Qwen2.5-1.5B-Instruct на val.csv.

- train.csv используется ТОЛЬКО для few-shot примеров.
- test.csv никогда не открывается.
- После каждого ответа сохраняется checkpoint CSV; при повторе готовые строки пропускаются.
- Два режима запускаются отдельно, чтобы не загружать модель дважды.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/train.csv"
VAL = ROOT / "data/processed/val.csv"
OUT_DIR = ROOT / "data/processed"
DOCS = ROOT / "docs"
LABELS = ("negative", "neutral", "positive")
FIELDS = ("id", "group_id", "brand", "text", "true_sentiment", "review_method",
          "prediction", "correct", "elapsed_seconds", "error")

# Шесть проверенных исходных сценариев из train, по два на каждый класс.
# Примеры выбираются детерминированно, только с ручной проверкой.
EXAMPLE_PAIRS = (
    ("Apple", "positive"),
    ("Huawei", "positive"),
    ("Samsung", "neutral"),
    ("Xiaomi", "neutral"),
    ("Samsung", "negative"),
    ("Huawei", "negative"),
)


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    needed = {"id", "group_id", "brand", "text", "sentiment", "review_method"}
    if not rows or not needed.issubset(rows[0]):
        raise ValueError(f"В {path.name} нет нужных столбцов: {sorted(needed)}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"В {path.name} повторяются ID")
    for row in rows:
        if row["sentiment"] not in LABELS or not row["text"].strip():
            raise ValueError(f"Некорректная метка или пустой текст: {row['id']}")
    return rows


def choose_examples(train, val):
    val_groups = {r["group_id"] for r in val}
    candidates = [r for r in train if r["review_method"] == "human_reviewed_seed"
                  and r["group_id"] not in val_groups]
    examples = []
    for brand, label in EXAMPLE_PAIRS:
        pool = sorted((r for r in candidates
                       if r["brand"] == brand and r["sentiment"] == label),
                      key=lambda r: r["id"])
        if not pool:
            raise ValueError(f"Нет проверенного few-shot примера для {brand}/{label}")
        row = pool[0]
        examples.append({k: row[k] for k in ("id", "group_id", "brand", "text", "sentiment")})
    if len({e["group_id"] for e in examples}) != len(examples):
        raise ValueError("Few-shot примеры должны быть из разных групп")
    return examples


def atomic_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temp, path)


def prepare_rows(val, checkpoint):
    rows = [dict(id=r["id"], group_id=r["group_id"], brand=r["brand"],
                 text=r["text"], true_sentiment=r["sentiment"],
                 review_method=r["review_method"], prediction="", correct="",
                 elapsed_seconds="", error="") for r in val]
    if checkpoint.exists():
        with checkpoint.open("r", encoding="utf-8-sig", newline="") as stream:
            previous = list(csv.DictReader(stream))
        if len(previous) != len(rows):
            raise ValueError(f"Checkpoint {checkpoint.name} содержит другое число записей")
        for row, old in zip(rows, previous):
            for key in ("id", "group_id", "brand", "text", "true_sentiment"):
                if row[key] != old.get(key):
                    raise ValueError(f"В checkpoint изменились данные {row['id']}: {key}")
            for key in ("prediction", "correct", "elapsed_seconds", "error"):
                row[key] = old.get(key, "")
    return rows


def canonical_content_hash(rows):
    """Хеш заголовков и значений CSV без зависимости от BOM и переносов строк."""
    fields = list(rows[0])
    content = [fields, [[row[field] for field in fields] for row in rows]]
    payload = json.dumps(
        content, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def score_and_save(rows, mode, name, pilot, input_hashes):
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, precision_score, recall_score,
                                 f1_score)
    invalid = [r for r in rows if r["prediction"] not in LABELS]
    if invalid:
        print(f"\nЗавершено не полностью: {len(invalid)} из {len(rows)} записей без допустимого ответа.")
        print("Повтори ту же команду: успешные ответы сохранятся, ошибки будут повторены.")
        return
    current_hashes = {
        "train": canonical_content_hash(read_csv(TRAIN)),
        "validation": canonical_content_hash(read_csv(VAL)),
    }
    if current_hashes != input_hashes:
        raise ValueError("Входные данные изменились во время оценки.")

    sys.path.insert(0, str(ROOT))
    from app.ml.qwen_model import MODEL_REVISION

    true = [r["true_sentiment"] for r in rows]
    pred = [r["prediction"] for r in rows]
    cm = confusion_matrix(true, pred, labels=LABELS)
    metrics = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "model_revision": MODEL_REVISION,
        "canonical_input_sha256": input_hashes,
        "mode": mode,
        "dataset": "val.csv",
        "pilot": pilot,
        "total_rows": len(rows),
        "correct": sum(a == b for a, b in zip(true, pred)),
        "accuracy": round(float(accuracy_score(true, pred)), 6),
        "macro_precision": round(float(precision_score(true, pred, labels=LABELS,
                                                  average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(true, pred, labels=LABELS,
                                            average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(true, pred, labels=LABELS,
                                    average="macro", zero_division=0)), 6),
        "labels": list(LABELS),
        "confusion_matrix": cm.tolist(),
        "per_class": classification_report(true, pred, labels=LABELS,
                                           output_dict=True, zero_division=0),
        "prediction_counts": dict(Counter(pred)),
        "total_inference_seconds": round(sum(float(r["elapsed_seconds"] or 0) for r in rows), 2),
        "evaluation_utc": datetime.now(timezone.utc).isoformat(),
        "notes": ["В текущем запуске используется validation; тест ранее применялся в других экспериментах.",
                  "Синтетические данные; 579 сообщений подтверждены вручную при видимых исходных метках."]
    }
    atomic_json(DOCS / f"{name}_metrics.json", metrics)
    report = [f"# Qwen2.5-1.5B-Instruct — {mode} ({'pilot' if pilot else 'validation'})",
              "", f"Сообщений: {len(rows)}. Test не использовался.", "",
              "| Метрика | Значение |", "|---|---:|",
              f"| Accuracy | {metrics['accuracy']:.4f} |",
              f"| Macro Precision | {metrics['macro_precision']:.4f} |",
              f"| Macro Recall | {metrics['macro_recall']:.4f} |",
              f"| Macro F1 | {metrics['macro_f1']:.4f} |", "",
              "## Матрица ошибок", "",
              "Строки — истинные метки, столбцы — предсказания.", "",
              "| Истина / Предсказание | negative | neutral | positive |",
              "|---|---:|---:|---:|"]
    for label, matrix_row in zip(LABELS, cm):
        report.append(f"| {label} | " + " | ".join(map(str, matrix_row)) + " |")
    report += ["", "## Ограничения", "",
               "Данные синтетические; часть меток подтверждена человеком при видимой исходной разметке.",
               "При few-shot примеры взяты только из train.csv.",
               "Оценка на validation; тест в этом запуске не читается и ранее уже использовался.", ""]
    (DOCS / f"{name}_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\n=== QWEN {mode.upper()} — {'PILOT' if pilot else 'VALIDATION'} ===")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall:    {metrics['macro_recall']:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    print(f"Ошибок: {len(rows) - metrics['correct']} / {len(rows)}")
    print(f"Отчёт: docs/{name}_report.md")
    print(f"Метрики: docs/{name}_metrics.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("zero-shot", "few-shot"), default="zero-shot")
    parser.add_argument("--limit", type=int, default=None, help="Пилотное число сообщений, например 6")
    parser.add_argument("--check", action="store_true", help="Проверить CSV и примеры, не загружая Qwen")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 180:
        parser.error("--limit должен быть между 1 и 180")
    train = read_csv(TRAIN)
    val = read_csv(VAL)
    input_hashes = {
        "train": canonical_content_hash(train),
        "validation": canonical_content_hash(val),
    }
    if len(val) != 180:
        raise ValueError(f"Ожидалось 180 сообщений в validation, получено {len(val)}")
    overlap = {r["group_id"] for r in train} & {r["group_id"] for r in val}
    if overlap:
        raise ValueError(f"Утечка групп train/val: {len(overlap)}")
    examples = choose_examples(train, val)
    frozen_path = DOCS / "qwen_few_shot_examples.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))

    if examples != frozen:
        raise ValueError("Few-shot примеры отличаются от зафиксированных.")
    print(f"Train: {len(train)}, validation: {len(val)}, пересечение групп: 0")
    print("Few-shot примеры ТОЛЬКО из train:")
    for e in examples:
        print(f"  {e['id']}: {e['brand']} / {e['sentiment']}")
    if args.check:
        print("Проверка прошла успешно. Qwen не загружалась.")
        return
    selected = val[:args.limit] if args.limit is not None else val
    pilot = args.limit is not None
    slug = args.mode.replace("-", "_")
    name = f"qwen_validation_{slug}" + (f"_pilot_{args.limit}" if pilot else "")
    checkpoint = OUT_DIR / f"{name}_predictions.csv"
    rows = prepare_rows(selected, checkpoint)
    pending = [r for r in rows if r["prediction"] not in LABELS]
    print(f"Режим: {args.mode}; прогресс: {len(rows)-len(pending)}/{len(rows)}")
    if pending:
        sys.path.insert(0, str(ROOT))
        import app.ml.qwen_model as qwen_module
        # Заменяем демонстрационные примеры из исходного модуля на 6 обучающих.
        qwen_module.EXAMPLES = [(e["brand"], e["text"], e["sentiment"]) for e in examples]
        model = qwen_module.QwenClassifier()
        for i, row in enumerate(rows, 1):
            if row["prediction"] in LABELS:
                continue
            started = time.monotonic()
            try:
                prediction = model.predict(row["text"], row["brand"], args.mode)
                if prediction not in LABELS:
                    raise ValueError(f"Неизвестная метка {prediction!r}")
                row["prediction"] = prediction
                row["correct"] = "1" if prediction == row["true_sentiment"] else "0"
                row["error"] = ""
            except Exception as exc:
                row["prediction"] = ""
                row["correct"] = ""
                row["error"] = f"{type(exc).__name__}: {exc}"[:500]
            row["elapsed_seconds"] = f"{time.monotonic()-started:.2f}"
            atomic_csv(checkpoint, rows)
            verdict = row["prediction"] or "ERROR"
            print(f"[{i:3d}/{len(rows)}] {row['id']}: {verdict}, эталон={row['true_sentiment']}, "
                  f"{row['elapsed_seconds']} с", flush=True)
    score_and_save(rows, args.mode, name, pilot, input_hashes)
    print(f"Предсказания: {checkpoint.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
