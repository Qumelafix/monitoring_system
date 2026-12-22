#!/usr/bin/env python3
"""Сравнить baseline, Qwen zero-shot и few-shot на одной validation выборке.

Запуск из корня репозитория:
    python scripts/compare_validation_models.py

Не открывает test.csv, не меняет исходные датасеты и предсказания.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
LABELS = ["negative", "neutral", "positive"]
SOURCES = {
    "baseline": (DATA / "baseline_val_predictions.csv", "predicted_sentiment"),
    "zero-shot": (DATA / "qwen_validation_zero_shot_predictions.csv", "prediction"),
    "few-shot": (DATA / "qwen_validation_few_shot_predictions.csv", "prediction"),
}


def load(path: Path, pred_col: str):
    if not path.is_file():
        raise FileNotFoundError(f"Нет файла: {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    needed = {"id", "group_id", "brand", "text", "true_sentiment", pred_col, "review_method"}
    if len(rows) != 180 or not rows or not needed.issubset(rows[0]):
        raise ValueError(f"Неверная структура или число строк ({len(rows)}): {path.name}")
    result = {}
    for r in rows:
        ident = r["id"]
        if ident in result:
            raise ValueError(f"Повторяется ID {ident} в {path.name}")
        if r["true_sentiment"] not in LABELS or r[pred_col] not in LABELS:
            raise ValueError(f"Недопустимая метка для {ident}: {path.name}")
        result[ident] = r
    return result


def escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def main():
    raw = {model: load(path, col) for model, (path, col) in SOURCES.items()}
    ids = list(raw["baseline"])
    if any(set(rows) != set(ids) for rows in raw.values()):
        raise ValueError("Не совпадают ID validation между моделями")
    val_path = DATA / "val.csv"
    if not val_path.is_file():
        raise FileNotFoundError(f"Нет исходного validation: {val_path}")
    with val_path.open(encoding="utf-8-sig", newline="") as f:
        val = {r["id"]: r for r in csv.DictReader(f)}
    if len(val) != 180 or set(val) != set(ids):
        raise ValueError("ID предсказаний не совпадают с val.csv")
    for ident in ids:
        b = raw["baseline"][ident]
        source = val[ident]
        for model, rows in raw.items():
            r = rows[ident]
            for key in ("group_id", "brand", "text", "review_method"):
                if r[key] != b[key] or r[key] != source[key]:
                    raise ValueError(f"Несовпадение {key} для {ident} в {model}")
            if r["true_sentiment"] != b["true_sentiment"] or r["true_sentiment"] != source["sentiment"]:
                raise ValueError(f"Несовпадение эталонной метки для {ident} в {model}")
    truth = [val[i]["sentiment"] for i in ids]
    preds = {model: [rows[i][col] for i in ids]
             for model, (path, col) in SOURCES.items()
             for rows in [raw[model]]}
    errors = {model: {i for i in ids if raw[model][i][SOURCES[model][1]] != val[i]["sentiment"]}
              for model in SOURCES}

    metrics = {}
    for model in SOURCES:
        p = preds[model]
        metrics[model] = {
            "accuracy": accuracy_score(truth, p),
            "precision": precision_score(truth, p, labels=LABELS, average="macro", zero_division=0),
            "recall": recall_score(truth, p, labels=LABELS, average="macro", zero_division=0),
            "f1": f1_score(truth, p, labels=LABELS, average="macro", zero_division=0),
        }

    lines = [
        "# Сравнение моделей на валидационной выборке", "",
        "Общий набор: `val.csv`, 180 сообщений. Сравнение выполнено по ID и проверено на совпадение текста, группы и эталонной метки.",
        "В тестовую выборку скрипт не обращался.", "",
        "| Метрика | Baseline | Qwen Zero-shot | Qwen Few-shot |",
        "|---|---:|---:|---:|",
    ]
    for label, key in (("Accuracy", "accuracy"), ("Macro Precision", "precision"),
                       ("Macro Recall", "recall"), ("Macro F1", "f1")):
        lines.append("| " + label + " | " + " | ".join(f"{metrics[m][key]:.4f}" for m in SOURCES) + " |")
    lines.append("| Ошибки | " + " | ".join(str(len(errors[m])) for m in SOURCES) + " |")
    lines += ["", "## Парное сравнение ответов", ""]
    for before, after in (("baseline", "zero-shot"), ("baseline", "few-shot"), ("zero-shot", "few-shot")):
        fixed = errors[before] - errors[after]
        new = errors[after] - errors[before]
        shared = errors[before] & errors[after]
        lines.append(f"- **{before} → {after}:** исправлено {len(fixed)}, появилось новых ошибок {len(new)}, общих ошибок {len(shared)}.")
    lines += ["", "## Ошибки Few-shot", "",
              "| ID | Бренд | Эталон | Few-shot | Zero-shot | Baseline | Исторический метод проверки | Сообщение |",
              "|---|---|---|---|---|---|---|---|"]
    for ident in ids:
        if ident not in errors["few-shot"]:
            continue
        v = val[ident]
        p = {m: raw[m][ident][SOURCES[m][1]] for m in SOURCES}
        lines.append("| " + " | ".join(escape(x) for x in (
            ident, v["brand"], v["sentiment"], p["few-shot"], p["zero-shot"],
            p["baseline"], v["review_method"], v["text"])) + " |")
    lines += ["", "## Ограничения", "",
              "- Все сообщения прошли ручную проверку. При последующем подтверждении 579 сообщений исходные метки были видны.",
              "- Разные варианты одного исходного сценария не являются независимыми наблюдениями.",
              "- Несовпадение предсказания с меткой не всегда означает ошибку модели: спорные метки требуют независимой экспертной проверки.",
              "- Validation не является независимой тестовой оценкой. Тестовая выборка уже использовалась и её ошибки изучались.", ""]

    DOCS.mkdir(parents=True, exist_ok=True)
    report = DOCS / "model_comparison_validation.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("=== СРАВНЕНИЕ ТРЁХ МОДЕЛЕЙ НА VALIDATION ===")
    for model in SOURCES:
        print(f"{model:10} | Accuracy {metrics[model]['accuracy']:.4f} | Macro F1 {metrics[model]['f1']:.4f} | Ошибок {len(errors[model])}")
    print(f"Zero-shot → Few-shot: исправлено {len(errors['zero-shot'] - errors['few-shot'])}; "
          f"новых ошибок {len(errors['few-shot'] - errors['zero-shot'])}; "
          f"общих {len(errors['zero-shot'] & errors['few-shot'])}")
    print("Исторические методы проверки среди ошибок Few-shot:", dict(Counter(val[i]["review_method"] for i in errors["few-shot"])))
    print(f"Отчёт: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
