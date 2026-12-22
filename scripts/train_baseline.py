#!/usr/bin/env python3
"""Train TF-IDF + Logistic Regression baseline and evaluate on validation only.

Run from repository root:
    python3 scripts/train_baseline.py

Inputs:
    data/processed/train.csv
    data/processed/val.csv

Outputs:
    models/baseline_tfidf_lr.joblib
    docs/baseline_val_metrics.json
    docs/baseline_val_report.md
    data/processed/baseline_val_predictions.csv

The test.csv file is deliberately NOT opened or used.
"""

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import joblib
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    from sklearn.pipeline import Pipeline
except ImportError as err:
    raise SystemExit(
        f"Не установлена зависимость: {err}.\n"
        "Установите: python3 -m pip install scikit-learn joblib"
    ) from err

TRAIN = Path("data/processed/train.csv")
VAL = Path("data/processed/val.csv")
MODEL_FILE = Path("models/baseline_tfidf_lr.joblib")
METRICS_FILE = Path("docs/baseline_val_metrics.json")
REPORT_FILE = Path("docs/baseline_val_report.md")
PRED_FILE = Path("data/processed/baseline_val_predictions.csv")

LABELS = ("negative", "neutral", "positive")
REQUIRED = {"id", "text", "sentiment", "group_id", "brand", "split"}
RANDOM_SEED = 42


def load_final_csv(path, expected_split, expected_len):
    if not path.is_file():
        raise ValueError(f"Не найден файл: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В {path} отсутствуют столбцы: {sorted(missing)}")
        rows = list(reader)

    if len(rows) != expected_len:
        raise ValueError(f"В {path} ожидалось {expected_len} сообщений, найдено {len(rows)}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Повторяющиеся ID в {path}")
    for r in rows:
        if not r["text"].strip():
            raise ValueError(f"Пустой текст: {r['id']}")
        if r["sentiment"] not in LABELS:
            raise ValueError(f"Неизвестная метка у {r['id']}: {r['sentiment']!r}")
        if r["split"] != expected_split:
            raise ValueError(f"У {r['id']} неверный split={r['split']!r}")
        if not r["group_id"].strip():
            raise ValueError(f"Пустой group_id у {r['id']}")
        if not r["brand"].strip():
            raise ValueError(f"Пустой бренд у {r['id']}")
    return rows


def canonical_content_hash(rows):
    """Хеш заголовков и значений CSV, независимый от BOM и переносов строк."""
    fields = list(rows[0])
    content = [fields, [[row[field] for field in fields] for row in rows]]
    payload = json.dumps(
        content, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main():
    train_rows = load_final_csv(TRAIN, "train", 840)
    val_rows = load_final_csv(VAL, "val", 180)
    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    train_groups = {r["group_id"] for r in train_rows}
    val_groups = {r["group_id"] for r in val_rows}
    if train_ids & val_ids:
        raise ValueError("Ошибка: одинаковые ID в train и val")
    if train_groups & val_groups:
        raise ValueError("ОШИБКА: есть общие group_id в train и val (утечка данных)")

    normalize = lambda s: re.sub(r"\s+", " ", s.casefold()).strip()
    train_texts = {normalize(r["text"]) for r in train_rows}
    val_texts = {normalize(r["text"]) for r in val_rows}
    if train_texts & val_texts:
        raise ValueError("ОШИБКА: одинаковые тексты в train и val")

    x_train = [r["text"] for r in train_rows]
    y_train = [r["sentiment"] for r in train_rows]
    x_val = [r["text"] for r in val_rows]
    y_val = [r["sentiment"] for r in val_rows]

    # No validation fit or hyperparameter tuning; explicit fixed baseline.
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            max_features=25000,
        )),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_SEED,
        )),
    ])

    model.fit(x_train, y_train)
    predictions = model.predict(x_val)
    true_labels = list(y_val)
    pred_labels = predictions.tolist()
    correctness = [a == b for a, b in zip(true_labels, pred_labels)]
    metrics = {
        "model": "TF-IDF (word 1-2 grams) + LogisticRegression",
        "train_file": str(TRAIN),
        "validation_file": str(VAL),
        "test_evaluated": False,
        "seed": RANDOM_SEED,
        "canonical_input_sha256": {
            "train": canonical_content_hash(train_rows),
            "validation": canonical_content_hash(val_rows),
        },
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "train_label_counts": dict(Counter(y_train)),
        "val_label_counts": dict(Counter(y_val)),
        "metrics": {
            "accuracy": float(accuracy_score(y_val, predictions)),
            "macro_precision": float(precision_score(y_val, predictions, labels=LABELS, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_val, predictions, labels=LABELS, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_val, predictions, labels=LABELS, average="macro", zero_division=0)),
        },
        "class_report": classification_report(
            y_val, predictions, labels=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows_are_true_labels": True,
            "values": confusion_matrix(y_val, predictions, labels=LABELS).tolist(),
        },
        "parameters": {
            "tfidf_ngram_range": [1, 2],
            "tfidf_min_df": 2,
            "tfidf_max_df": 0.95,
            "tfidf_sublinear_tf": True,
            "tfidf_max_features": 25000,
            "logreg_C": 1.0,
            "logreg_max_iter": 1000,
            "logreg_solver": "lbfgs",
        },
        "versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "limitations": [
            "Данные синтетические; результат на val не показывает качество на реальных соцсетях.",
            "Часть меток подтверждена человеком при видимой исходной разметке.",
            "Выборки разделены по group_id, а не по отдельным сообщениям.",
            "Тестовая выборка не используется при обучении и подборе модели.",
        ],
    }
    for path in (MODEL_FILE, METRICS_FILE, REPORT_FILE, PRED_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)

    # All artifacts from the same trained model; validation predictions can be
    # reused for qualitative error analysis, never to retrain on validation.
    joblib.dump(model, MODEL_FILE)
    metrics["model_sha256"] = hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest()
    with METRICS_FILE.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
        f.write("\n")

    with PRED_FILE.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["id", "group_id", "brand", "text", "true_sentiment",
                  "predicted_sentiment", "correct", "review_method"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record, true_label, pred_label, correct in zip(val_rows, true_labels, pred_labels, correctness):
            writer.writerow({
                "id": record["id"], "group_id": record["group_id"],
                "brand": record["brand"], "text": record["text"],
                "true_sentiment": true_label, "predicted_sentiment": pred_label,
                "correct": int(correct), "review_method": record.get("review_method", ""),
            })

    cm = metrics["confusion_matrix"]["values"]
    lines = [
        "# Baseline: TF-IDF + Logistic Regression — validation",
        "",
        f"Обучение: {len(train_rows)} сообщений ({len(train_groups)} групп); "
        f"валидация: {len(val_rows)} сообщений ({len(val_groups)} групп).",
        "Тестовую выборку не использовали.",
        "",
        "## Метрики",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| Accuracy | {metrics['metrics']['accuracy']:.4f} |",
        f"| Macro Precision | {metrics['metrics']['macro_precision']:.4f} |",
        f"| Macro Recall | {metrics['metrics']['macro_recall']:.4f} |",
        f"| Macro F1 | {metrics['metrics']['macro_f1']:.4f} |",
        "",
        "## Матрица ошибок (строки — истинные метки, столбцы — предсказания)",
        "",
        "| Истина / Предсказание | negative | neutral | positive |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {label} | {cm[i][0]} | {cm[i][1]} | {cm[i][2]} |"
        for i, label in enumerate(LABELS)
    )
    lines.extend([
        "",
        "## Качество по классам",
        "",
        "| Класс | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ])
    for label in LABELS:
        r = metrics["class_report"][label]
        lines.append(
            f"| {label} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1-score']:.4f} | {int(r['support'])} |"
        )
    lines.extend([
        "", f"Ошибок на валидации: {sum(not x for x in correctness)} из {len(val_rows)}.",
        "", "## Особенности эксперимента", "",
        "TF-IDF обучен только на train; гиперпараметры baseline заданы заранее.",
        "Разбиение выполнено по group_id, чтобы исключить пересечение вариантов одного сценария.",
        "Датасет синтетический; часть меток подтверждена при видимой исходной разметке, "
        "поэтому абсолютные метрики могут быть оптимистичными или шумными.",
        "", "## Файлы", "",
        f"Модель: `{MODEL_FILE}`. Метрики: `{METRICS_FILE}`. "
        f"Предсказания валидации: `{PRED_FILE}`.",
        "",
    ])
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("\n=== BASELINE: TF-IDF + LOGISTIC REGRESSION ===")
    print(f"Train: {len(train_rows)} сообщений / {len(train_groups)} групп")
    print(f"Validation: {len(val_rows)} сообщений / {len(val_groups)} групп")
    print("Пересечение групп train/val: 0")
    print("Test: не использовался")
    print("Классы:", dict(Counter(y_train)))
    print(f"Accuracy:        {metrics['metrics']['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['metrics']['macro_precision']:.4f}")
    print(f"Macro Recall:    {metrics['metrics']['macro_recall']:.4f}")
    print(f"Macro F1:        {metrics['metrics']['macro_f1']:.4f}")
    print(f"Ошибок на validation: {sum(not x for x in correctness)} / {len(val_rows)}")
    print(f"Модель: {MODEL_FILE}")
    print(f"Отчёт: {REPORT_FILE}")
    print(f"Метрики: {METRICS_FILE}")
    print(f"Предсказания: {PRED_FILE}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        raise SystemExit(f"Ошибка: {e}") from e
