#!/usr/bin/env python3
"""Однократная заключительная оценка baseline и Qwen Few-shot на test_final.csv.

Запуск из корня репозитория:
  python scripts/evaluate_final_test.py --check
  python scripts/evaluate_final_test.py --run

Условия: никаких новых обучений/подборов на test. Baseline загружается из
зафиксированного joblib; few-shot использует те же шесть train-примеров,
что и в validation. Скрипт не меняет train/val/test и умеет продолжать
прерванное получение предсказаний Qwen.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
MODEL = ROOT / "models" / "baseline_tfidf_lr.joblib"
LABELS = ("negative", "neutral", "positive")
EXAMPLE_IDS = ("S002_V0", "S028_V0", "S013_V0", "S022_V0", "S016_V0", "S034_V0")
SPLIT_SIZES = {"train": 840, "val": 180, "test": 180}
QWEN_CSV = DATA / "qwen_test_few_shot_predictions.csv"
BASELINE_CSV = DATA / "baseline_test_predictions.csv"
QWEN_FIELDS = ("id", "group_id", "brand", "text", "true_sentiment", "review_method",
               "prediction", "correct", "elapsed_seconds", "error")
BASELINE_FIELDS = ("id", "group_id", "brand", "text", "true_sentiment", "review_method",
                   "predicted_sentiment", "correct")


def read_split(name):
    path = DATA / f"{name}_final.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Не найден {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        necessary = {"id", "group_id", "brand", "text", "sentiment", "split", "review_method"}
        if not necessary.issubset(reader.fieldnames or []):
            raise ValueError(f"Не хватает столбцов в {path.name}: {sorted(necessary - set(reader.fieldnames or []))}")
        rows = list(reader)
    if len(rows) != SPLIT_SIZES[name]:
        raise ValueError(f"В {path.name}: {len(rows)} строк, ожидалось {SPLIT_SIZES[name]}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Повторные id в {path.name}")
    for r in rows:
        if r["split"] != name or not r["group_id"].strip() or not r["text"].strip() or r["sentiment"] not in LABELS:
            raise ValueError(f"Некорректная запись {r['id']} в {path.name}")
    return rows


def atomic_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(temporary, path)


def atomic_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(temporary, path)


def load_and_check():
    train = read_split("train")
    val = read_split("val")
    test = read_split("test")
    split_rows = {"train": train, "val": val, "test": test}
    for i, a in enumerate(split_rows):
        for b in list(split_rows)[i + 1:]:
            id_overlap = {r["id"] for r in split_rows[a]} & {r["id"] for r in split_rows[b]}
            group_overlap = {r["group_id"] for r in split_rows[a]} & {r["group_id"] for r in split_rows[b]}
            if id_overlap or group_overlap:
                raise ValueError(f"Утечка между {a}/{b}: id={len(id_overlap)}, групп={len(group_overlap)}")
    if not MODEL.is_file():
        raise FileNotFoundError(f"Не найдена обученная baseline: {MODEL}")

    # Тот же выбор шести примеров, который использовался на validation.
    from evaluate_qwen import choose_examples
    chosen = choose_examples(train, val)
    chosen_ids = tuple(r["id"] for r in chosen)
    if chosen_ids != EXAMPLE_IDS:
        raise ValueError(f"Few-shot примеры отличаются от validation! {chosen_ids} вместо {EXAMPLE_IDS}")
    test_ids = {r["id"] for r in test}
    if test_ids & set(EXAMPLE_IDS):
        raise ValueError("Есть few-shot пример в тестовом наборе")
    frozen = DOCS / "qwen_few_shot_examples.json"
    if frozen.exists():
        previous = json.loads(frozen.read_text(encoding="utf-8"))
        if previous != chosen:
            raise ValueError("Few-shot примеры не совпадают с сохранёнными в docs/qwen_few_shot_examples.json")
    print("=== ПРОВЕРКА ПЕРЕД ФИНАЛЬНЫМ ТЕСТОМ ===")
    print("Train / Validation / Test: 840 / 180 / 180")
    print("Общих ID и групп между выборками: 0")
    print("Baseline: сохранённая обученная модель, без переобучения")
    print("Qwen Few-shot: 6 фиксированных примеров из train:")
    for item in chosen:
        print(f"  {item['id']} — {item['brand']} / {item['sentiment']}")
    print("Проверка завершена; предсказания НЕ выполнялись.")
    return test, chosen


def baseline_predict(test):
    # joblib.load безопасно применять только к собственному доверенному файлу проекта.
    import joblib
    from sklearn.pipeline import Pipeline
    pipeline = joblib.load(MODEL)
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Файл baseline не содержит ожидаемый sklearn Pipeline")
    if "tfidf" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
        raise ValueError("Неожиданная структура baseline Pipeline")
    predicted = list(pipeline.predict([r["text"] for r in test]))
    if any(p not in LABELS for p in predicted):
        raise ValueError("Baseline вернула неизвестный класс")
    rows = []
    for orig, pred in zip(test, predicted):
        rows.append({
            "id": orig["id"], "group_id": orig["group_id"], "brand": orig["brand"],
            "text": orig["text"], "true_sentiment": orig["sentiment"],
            "review_method": orig["review_method"], "predicted_sentiment": pred,
            "correct": "1" if pred == orig["sentiment"] else "0",
        })
    atomic_csv(BASELINE_CSV, rows, BASELINE_FIELDS)
    print("Baseline: все 180 предсказаний получены (без обучения).")
    return predicted


def qwen_predict(test, chosen):
    rows = [{
        "id": r["id"], "group_id": r["group_id"], "brand": r["brand"],
        "text": r["text"], "true_sentiment": r["sentiment"],
        "review_method": r["review_method"], "prediction": "", "correct": "",
        "elapsed_seconds": "", "error": "",
    } for r in test]
    if QWEN_CSV.exists():
        with QWEN_CSV.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not set(QWEN_FIELDS).issubset(reader.fieldnames or []):
                raise ValueError("В существующем checkpoint Qwen не хватает полей")
            saved = list(reader)
        if len(saved) != len(rows):
            raise ValueError("Checkpoint Qwen имеет другую длину")
        for fresh, old in zip(rows, saved):
            for field in ("id", "group_id", "brand", "text", "true_sentiment", "review_method"):
                if fresh[field] != old.get(field):
                    raise ValueError(f"Checkpoint Qwen несовместим с тестом: {fresh['id']}, {field}")
            for field in ("prediction", "correct", "elapsed_seconds", "error"):
                fresh[field] = old[field]
    done = sum(r["prediction"] in LABELS for r in rows)
    print(f"Qwen Few-shot: готово {done}/180")
    if done != len(rows):
        sys.path.insert(0, str(ROOT))
        import app.ml.qwen_model as qwen_module
        qwen_module.EXAMPLES = [(r["brand"], r["text"], r["sentiment"]) for r in chosen]
        model = qwen_module.QwenClassifier()
        for idx, r in enumerate(rows, 1):
            if r["prediction"] in LABELS:
                continue
            started = time.monotonic()
            try:
                answer = model.predict(r["text"], r["brand"], "few-shot")
                if answer not in LABELS:
                    raise ValueError(f"Недопустимый ответ: {answer!r}")
                r["prediction"] = answer
                r["correct"] = "1" if answer == r["true_sentiment"] else "0"
                r["error"] = ""
            except Exception as exc:
                r["prediction"] = ""
                r["correct"] = ""
                r["error"] = f"{type(exc).__name__}: {exc}"[:500]
            r["elapsed_seconds"] = f"{time.monotonic() - started:.2f}"
            atomic_csv(QWEN_CSV, rows, QWEN_FIELDS)
            print(f"[{idx:3d}/180] {r['id']}: {r['prediction'] or 'ERROR'}, "
                  f"эталон={r['true_sentiment']}", flush=True)
    missing = [r["id"] for r in rows if r["prediction"] not in LABELS]
    if missing:
        raise RuntimeError(f"Qwen не завершила {len(missing)} запросов. Повтори --run для продолжения")
    return [r["prediction"] for r in rows]


def metrics_for(name, test, predictions):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, confusion_matrix, classification_report)
    correct = [r["sentiment"] for r in test]
    return {
        "model": name, "dataset": "test_final.csv", "rows": len(test),
        "groups": len({r["group_id"] for r in test}),
        "correct": sum(a == b for a, b in zip(correct, predictions)),
        "accuracy": round(float(accuracy_score(correct, predictions)), 6),
        "macro_precision": round(float(precision_score(correct, predictions, labels=LABELS, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(correct, predictions, labels=LABELS, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(correct, predictions, labels=LABELS, average="macro", zero_division=0)), 6),
        "labels": list(LABELS),
        "confusion_matrix": confusion_matrix(correct, predictions, labels=LABELS).tolist(),
        "per_class": classification_report(correct, predictions, labels=LABELS,
                                           output_dict=True, zero_division=0),
        "evaluation_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Финальная однократная оценка. Промпт и гиперпараметры выбраны на validation до test.",
    }


def format_matrix(matrix):
    lines = ["| Истина / Ответ | negative | neutral | positive |", "|---|---:|---:|---:|"]
    for label, row in zip(LABELS, matrix):
        lines.append(f"| {label} | " + " | ".join(map(str, row)) + " |")
    return lines


def format_table(text):
    return str(text).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def finish_report(test, bpred, qpred):
    b = metrics_for("TF-IDF + Logistic Regression (frozen joblib)", test, bpred)
    q = metrics_for("Qwen2.5-1.5B-Instruct Few-shot (frozen examples)", test, qpred)
    atomic_json(DOCS / "baseline_test_metrics.json", b)
    atomic_json(DOCS / "qwen_test_few_shot_metrics.json", q)
    b_bad = {r["id"] for r, p in zip(test, bpred) if r["sentiment"] != p}
    q_bad = {r["id"] for r, p in zip(test, qpred) if r["sentiment"] != p}
    lines = [
        "# Финальное сравнение моделей — test", "",
        "Однократная финальная оценка на `test_final.csv`: 180 сообщений, 36 групп.",
        "Baseline загружена из зафиксированного `.joblib` без переобучения; Qwen Few-shot",
        "использует шесть примеров из `train_final.csv`, выбранных до открытия теста.", "",
        "| Метрика | Baseline | Qwen Few-shot |", "|---|---:|---:|",
    ]
    for label, key in (("Accuracy", "accuracy"), ("Macro Precision", "macro_precision"),
                       ("Macro Recall", "macro_recall"), ("Macro F1", "macro_f1")):
        lines.append(f"| {label} | {b[key]:.4f} | {q[key]:.4f} |")
    lines += [
        f"| Ошибок | {len(b_bad)} | {len(q_bad)} |", "",
        "## Матрица ошибок: Baseline", "",
        *format_matrix(b["confusion_matrix"]), "",
        "## Матрица ошибок: Qwen Few-shot", "",
        *format_matrix(q["confusion_matrix"]), "",
        "## Парное сравнение", "",
        f"- Few-shot исправила {len(b_bad - q_bad)} ошибок baseline; допустила {len(q_bad - b_bad)} новых; общих ошибок: {len(b_bad & q_bad)}.", "",
        "## Ошибки Qwen Few-shot", "",
        "| ID | Бренд | Истина | Qwen | Baseline | Проверка | Текст |",
        "|---|---|---|---|---|---|---|",
    ]
    for r, bp, qp in zip(test, bpred, qpred):
        if r["sentiment"] == qp:
            continue
        lines.append("| " + " | ".join(format_table(x) for x in (
            r["id"], r["brand"], r["sentiment"], qp, bp,
            r["review_method"], r["text"])) + " |")
    lines += ["", "## Ограничения", "",
              "- Набор полностью синтетический, реальные соцсети не исследовались.",
              "- Часть эталонных меток имеет только автоматическую проверку.",
              "- Пять вариантов одного сценария коррелируют: 180 сообщений соответствуют 36 группам.",
              "- Промпты, примеры Few-shot и гиперпараметры нельзя изменять после просмотра test.", ""]
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "model_comparison_test.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n=== ФИНАЛЬНЫЙ TEST: СРАВНЕНИЕ МОДЕЛЕЙ ===")
    for label, m in (("Baseline", b), ("Qwen Few-shot", q)):
        print(f"{label:14} | Accuracy {m['accuracy']:.4f} | Macro F1 {m['macro_f1']:.4f} | "
              f"Macro Precision {m['macro_precision']:.4f} | Ошибок {180 - m['correct']}")
    print("Сравнение: docs/model_comparison_test.md")
    print("Метрики: docs/baseline_test_metrics.json, docs/qwen_test_few_shot_metrics.json")
    print("Предсказания: data/processed/baseline_test_predictions.csv, "
          "data/processed/qwen_test_few_shot_predictions.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Только проверка структуры без предсказаний")
    group.add_argument("--run", action="store_true", help="Запустить окончательную оценку обоих моделей")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "scripts"))
    test, chosen = load_and_check()
    if args.check:
        return
    print("\nВыполняется финальный тест с ранее зафиксированными настройками.")
    bpred = baseline_predict(test)
    qpred = qwen_predict(test, chosen)
    finish_report(test, bpred, qpred)


if __name__ == "__main__":
    main()
