#!/usr/bin/env python3
"""Post-audit sensitivity study on v2 train/validation only.

Run from the project root:
    python scripts/evaluate_v2_sensitivity.py --check
    python scripts/evaluate_v2_sensitivity.py --run

The script never reads test data and never overwrites v1 model/results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
MODEL_PATH = ROOT / "models" / "baseline_tfidf_lr.joblib"
TRAIN_PATH = DATA / "train_v2.csv"
VAL_PATH = DATA / "val_v2.csv"
EXAMPLES_PATH = DOCS / "qwen_few_shot_examples.json"
PREDICTIONS_PATH = DATA / "v2_sensitivity_val_predictions.csv"
METRICS_PATH = DOCS / "v2_sensitivity_metrics.json"
REPORT_PATH = DOCS / "v2_sensitivity_report.md"
LABELS = ("negative", "neutral", "positive")
EXPECTED_EXAMPLE_IDS = ("S002_V0", "S028_V0", "S013_V0", "S022_V0", "S016_V0", "S034_V0")
BASE_FIELDS = ("id", "group_id", "brand", "text", "true_sentiment", "review_method")
PRED_FIELDS = BASE_FIELDS + (
    "baseline_v1_prediction", "baseline_v2_retrained_prediction",
    "qwen_zero_shot_prediction", "qwen_few_shot_prediction",
    "qwen_zero_shot_error", "qwen_few_shot_error",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_split(path: Path, expected_count: int, split_name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        needed = {"id", "group_id", "brand", "text", "sentiment", "split", "review_method"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"В {path.name} отсутствуют поля: {sorted(needed - set(reader.fieldnames or []))}")
        rows = list(reader)
    if len(rows) != expected_count:
        raise ValueError(f"{path.name}: строк {len(rows)}, ожидалось {expected_count}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Повторяющиеся ID в {path.name}")
    for row in rows:
        if row["split"] != split_name or row["sentiment"] not in LABELS or not row["text"].strip():
            raise ValueError(f"Некорректная запись {row['id']} в {path.name}")
    return rows


def atomic_csv(path: Path, rows, fields):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def atomic_json(path: Path, data):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temp, path)


def load_inputs():
    train = read_split(TRAIN_PATH, 840, "train")
    val = read_split(VAL_PATH, 180, "val")
    train_groups = {row["group_id"] for row in train}
    val_groups = {row["group_id"] for row in val}
    if train_groups & val_groups:
        raise ValueError("Обнаружено пересечение group_id между v2 train и val")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Не найдена зафиксированная baseline: {MODEL_PATH}")
    if not EXAMPLES_PATH.is_file():
        raise FileNotFoundError(f"Не найдены фиксированные Qwen-примеры: {EXAMPLES_PATH}")
    examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    if tuple(item["id"] for item in examples) != EXPECTED_EXAMPLE_IDS:
        raise ValueError("Список фиксированных Qwen few-shot примеров отличается от исходного")
    if {item["group_id"] for item in examples} & val_groups:
        raise ValueError("Few-shot examples пересекаются с validation по group_id")
    if not {item["group_id"] for item in examples}.issubset(train_groups):
        raise ValueError("Не все few-shot examples входят в v2 train")
    return train, val, examples


def prepare_output_rows(val):
    rows = []
    for item in val:
        rows.append({
            "id": item["id"], "group_id": item["group_id"], "brand": item["brand"],
            "text": item["text"], "true_sentiment": item["sentiment"],
            "review_method": item["review_method"],
            "baseline_v1_prediction": "", "baseline_v2_retrained_prediction": "",
            "qwen_zero_shot_prediction": "", "qwen_few_shot_prediction": "",
            "qwen_zero_shot_error": "", "qwen_few_shot_error": "",
        })
    if PREDICTIONS_PATH.exists():
        with PREDICTIONS_PATH.open(encoding="utf-8-sig", newline="") as stream:
            old_rows = list(csv.DictReader(stream))
        if len(old_rows) != len(rows):
            raise ValueError("Существующий v2 checkpoint имеет другое число строк")
        for fresh, old in zip(rows, old_rows):
            for key in BASE_FIELDS:
                expected = fresh["true_sentiment"] if key == "true_sentiment" else fresh[key]
                old_key = "true_sentiment" if key == "true_sentiment" else key
                if expected != old.get(old_key, ""):
                    raise ValueError(f"Checkpoint несовместим с v2 validation: {fresh['id']} / {key}")
            for key in PRED_FIELDS[len(BASE_FIELDS):]:
                fresh[key] = old.get(key, "")
    return rows


def metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "errors": int(sum(a != b for a, b in zip(y_true, y_pred))),
    }


def run_baselines(train, val, rows):
    import joblib
    from sklearn.base import clone
    saved = joblib.load(MODEL_PATH)
    old_pred = list(saved.predict([r["text"] for r in val]))
    if any(label not in LABELS for label in old_pred):
        raise ValueError("Зафиксированная baseline вернула неизвестный класс")
    updated = clone(saved)
    updated.fit([r["text"] for r in train], [r["sentiment"] for r in train])
    new_pred = list(updated.predict([r["text"] for r in val]))
    for row, old, new in zip(rows, old_pred, new_pred):
        row["baseline_v1_prediction"] = old
        row["baseline_v2_retrained_prediction"] = new
    atomic_csv(PREDICTIONS_PATH, rows, PRED_FIELDS)
    return old_pred, new_pred


def run_qwen(val, examples, rows):
    if all(row["qwen_zero_shot_prediction"] in LABELS for row in rows) and all(
        row["qwen_few_shot_prediction"] in LABELS for row in rows
    ):
        return
    sys.path.insert(0, str(ROOT))
    import app.ml.qwen_model as qwen_module
    qwen_module.EXAMPLES = [(e["brand"], e["text"], e["sentiment"]) for e in examples]
    model = qwen_module.QwenClassifier()
    for mode, field, error_field in (
        ("zero-shot", "qwen_zero_shot_prediction", "qwen_zero_shot_error"),
        ("few-shot", "qwen_few_shot_prediction", "qwen_few_shot_error"),
    ):
        completed = sum(row[field] in LABELS for row in rows)
        print(f"Qwen {mode}: checkpoint {completed}/180")
        for index, (source, row) in enumerate(zip(val, rows), 1):
            if row[field] in LABELS:
                continue
            try:
                prediction = model.predict(source["text"], source["brand"], mode)
                if prediction not in LABELS:
                    raise ValueError(f"Неизвестная метка: {prediction!r}")
                row[field] = prediction
                row[error_field] = ""
            except Exception as exc:
                row[field] = ""
                row[error_field] = f"{type(exc).__name__}: {exc}"[:500]
            atomic_csv(PREDICTIONS_PATH, rows, PRED_FIELDS)
            print(f"[{mode} {index:03d}/180] {row['id']}: {row[field] or 'ERROR'}", flush=True)
        failures = [row["id"] for row in rows if row[field] not in LABELS]
        if failures:
            raise RuntimeError(f"Qwen {mode}: ошибки на {len(failures)} строках; checkpoint сохранён")


def save_report(train, val, examples, old_pred, new_pred, rows):
    y_true = [r["sentiment"] for r in val]
    predictions = {
        "baseline_v1_fixed": old_pred,
        "baseline_v2_retrained": new_pred,
        "qwen_zero_shot": [r["qwen_zero_shot_prediction"] for r in rows],
        "qwen_few_shot": [r["qwen_few_shot_prediction"] for r in rows],
    }
    result = {
        "study": "post-audit v2 validation sensitivity analysis",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": len(train), "train_groups": len({r["group_id"] for r in train}),
        "validation_rows": len(val), "validation_groups": len({r["group_id"] for r in val}),
        "test_read": False,
        "few_shot_example_ids": [e["id"] for e in examples],
        "input_sha256": {"train_v2.csv": sha256(TRAIN_PATH), "val_v2.csv": sha256(VAL_PATH)},
        "metrics": {name: metrics(y_true, pred) for name, pred in predictions.items()},
        "limitations": [
            "Исследование проведено после просмотра исходных test-результатов.",
            "Результаты относятся только к validation v2 и не являются новой независимой финальной оценкой.",
            "579 записей были подтверждены при видимых исходных метках; проверка не была слепой.",
            "Датасет синтетический; варианты одного сценария связаны.",
        ],
    }
    atomic_json(METRICS_PATH, result)
    names = {
        "baseline_v1_fixed": "Baseline v1, без переобучения",
        "baseline_v2_retrained": "Baseline, переобученная на train v2",
        "qwen_zero_shot": "Qwen zero-shot",
        "qwen_few_shot": "Qwen few-shot, прежние 6 примеров",
    }
    lines = [
        "# Шаг 51 — анализ чувствительности на датасете v2", "",
        "**Исполнитель: ML-инженер.** Оценка выполнена на v2 validation; v2 test не открывался.", "",
        f"Train: {len(train)} сообщений / {len({r['group_id'] for r in train})} групп.",
        f"Validation: {len(val)} сообщений / {len({r['group_id'] for r in val})} групп.", "",
        "## Метрики на validation v2", "",
        "| Модель | Accuracy | Macro Precision | Macro Recall | Macro F1 | Ошибок |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, title in names.items():
        m = result["metrics"][key]
        lines.append(f"| {title} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['errors']} |")
    lines += [
        "", "Baseline v1 использует зафиксированную модель. Baseline v2 создана клонированием её конфигурации и переобучена только на train v2.",
        "Qwen использует прежние few-shot-примеры из train; test не читался.", "",
        "## Ограничения", "",
        "- Это анализ чувствительности после просмотра первоначальных test-результатов, а не новая независимая финальная оценка.",
        "- Ручная проверка 579 сообщений выполнялась при видимых исходных метках; это не слепая разметка.",
        "- Датасет синтетический, а пять вариантов каждого сценария зависимы.",
        "- Артефакты v1 не изменялись. Полные метрики и SHA-256 входных v2-файлов записаны в `docs/v2_sensitivity_metrics.json`.", "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт: {REPORT_PATH.relative_to(ROOT)}")
    print(f"Метрики: {METRICS_PATH.relative_to(ROOT)}")
    print(f"Предсказания: {PREDICTIONS_PATH.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Проверить входы без инференса")
    group.add_argument("--run", action="store_true", help="Выполнить анализ")
    args = parser.parse_args()
    train, val, examples = load_inputs()
    print("=== ШАГ 51: V2 SENSITIVITY CHECK ===")
    print(f"Train v2: {len(train)} / {len({r['group_id'] for r in train})} групп")
    print(f"Validation v2: {len(val)} / {len({r['group_id'] for r in val})} групп")
    print("Few-shot IDs:", ", ".join(e["id"] for e in examples))
    print("test не читается; v1-модель и v1-отчёты не перезаписываются")
    if args.check:
        print("Проверка успешна. Обучение и инференс не выполнялись.")
        return
    rows = prepare_output_rows(val)
    old_pred, new_pred = run_baselines(train, val, rows)
    run_qwen(val, examples, rows)
    save_report(train, val, examples, old_pred, new_pred, rows)


if __name__ == "__main__":
    main()
