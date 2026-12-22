#!/usr/bin/env python3
"""Descriptive subgroup analysis of previously saved model predictions.

Run from the repository root (within .venv):
    python scripts/evaluate_model_subgroups.py

This script NEVER trains, loads inference models, changes labels, tunes prompts,
changes prediction CSVs, or makes new test predictions. It only reads fixed CSVs.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
LABELS = ("negative", "neutral", "positive")
SIZES = {"train": 840, "val": 180, "test": 180}
MODELS = {
    "val": {
        "baseline": ("baseline_val_predictions.csv", "predicted_sentiment"),
        "Qwen zero-shot": ("qwen_validation_zero_shot_predictions.csv", "prediction"),
        "Qwen few-shot": ("qwen_validation_few_shot_predictions.csv", "prediction"),
    },
    "test": {
        "baseline": ("test_repeat_predictions.csv", "baseline_prediction"),
        "Qwen few-shot": ("test_repeat_predictions.csv", "qwen_prediction"),
    },
}
BRANDS = ("Apple", "Samsung", "Xiaomi", "Huawei")
LENGTH_BUCKETS = ("short_<=80", "medium_81-120", "long_>120")
REVIEW_ORDER = ("human_reviewed_seed", "human_reviewed_variant", "automatic_screening_only")


def load_csv(path: Path, required: set[str], expected_len: int) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Не найден файл: {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: отсутствуют столбцы {sorted(missing)}")
        rows = list(reader)
    if len(rows) != expected_len:
        raise ValueError(f"{path.name}: ожидалось {expected_len} строк, найдено {len(rows)}")
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or any(not ident.strip() for ident in by_id):
        raise ValueError(f"{path.name}: повторные/пустые ID")
    return by_id


def group_length(text: str) -> str:
    length = len(text.strip())
    if length <= 80:
        return LENGTH_BUCKETS[0]
    if length <= 120:
        return LENGTH_BUCKETS[1]
    return LENGTH_BUCKETS[2]


def source_data():
    needed = {"id", "group_id", "brand", "text", "sentiment", "source", "review_method", "split"}
    data = {split: load_csv(DATA / f"{split}.csv", needed, size)
            for split, size in SIZES.items()}
    group_sets = {}
    for split, rows in data.items():
        group_sets[split] = set()
        groups = Counter()
        for row in rows.values():
            if row["split"] != split or row["sentiment"] not in LABELS:
                raise ValueError(f"{split}: неверная метка/split для {row['id']}")
            if not row["text"].strip() or not row["group_id"].strip():
                raise ValueError(f"{split}: пустой text/group_id для {row['id']}")
            if row["brand"] not in BRANDS or not row["source"].strip() or not row["review_method"].strip():
                raise ValueError(f"{split}: неверный brand/source/review_method у {row['id']}")
            group_sets[split].add(row["group_id"])
            groups[row["group_id"]] += 1
        if any(count != 5 for count in groups.values()):
            raise ValueError(f"{split}: группа должна содержать ровно 5 вариантов")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(data[a]) & set(data[b]) or group_sets[a] & group_sets[b]:
            raise ValueError(f"Утечка между {a} и {b}: совпадают ID или группы")
    return data


def predictions(data):
    result = {}
    required_base = {"id", "group_id", "brand", "text", "true_sentiment"}
    for split, models in MODELS.items():
        result[split] = {}
        for model, (filename, pred_column) in models.items():
            source = load_csv(DATA / filename, required_base | {pred_column}, SIZES[split])
            if set(source) != set(data[split]):
                raise ValueError(f"{filename}: ID не совпадают с {split}.csv")
            for ident, row in source.items():
                original = data[split][ident]
                if split == "val" and row.get("review_method") != original["review_method"]:
                    raise ValueError(f"{filename}: отличается исторический review_method для {ident}")
                for pfield, ofield in (("group_id", "group_id"), ("brand", "brand"),
                                       ("text", "text"), ("true_sentiment", "sentiment")):
                    if row[pfield] != original[ofield]:
                        raise ValueError(f"{filename}: отличается {pfield} для {ident}")
                if row[pred_column] not in LABELS:
                    raise ValueError(f"{filename}: отсутствует предсказание у {ident}")
            result[split][model] = {ident: row[pred_column] for ident, row in source.items()}
    return result


def quality(ids, dataset, model_predictions):
    true = [dataset[ident]["sentiment"] for ident in ids]
    predicted = [model_predictions[ident] for ident in ids]
    # Score only true classes present in subgroup; note missing ones explicitly.
    present = [name for name in LABELS if name in set(true)]
    correct = sum(a == b for a, b in zip(true, predicted))
    affected_groups = {dataset[i]["group_id"] for i in ids if model_predictions[i] != dataset[i]["sentiment"]}
    return {
        "n": len(ids),
        "groups": len({dataset[i]["group_id"] for i in ids}),
        "support": dict(Counter(true)),
        "labels_present": present,
        "missing_true_labels": [name for name in LABELS if name not in present],
        "correct": correct,
        "errors": len(ids) - correct,
        "groups_with_error": len(affected_groups),
        "accuracy": round(float(accuracy_score(true, predicted)), 6),
        "macro_precision": round(float(precision_score(true, predicted, labels=present, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(true, predicted, labels=present, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(true, predicted, labels=present, average="macro", zero_division=0)), 6),
    }


def subgroup_key(row, dimension):
    if dimension == "brand":
        return row["brand"]
    if dimension == "length":
        return group_length(row["text"])
    if dimension == "source":
        return row["source"]
    if dimension == "review_method":
        return row["review_method"]
    raise AssertionError(dimension)


def markdown_table(headers, items):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|"]
    for item in items:
        lines.append("| " + " | ".join(str(v) for v in item) + " |")
    return lines



def canonical_csv_hash(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    content = [fields, [[row[field] for field in fields] for row in rows]]
    payload = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_context():
    def load_json(path):
        return json.loads(path.read_text(encoding="utf-8"))

    passport = load_json(DOCS / "dataset_passport.json")
    baseline = load_json(DOCS / "baseline_val_metrics.json")
    zero = load_json(DOCS / "qwen_validation_zero_shot_metrics.json")
    few = load_json(DOCS / "qwen_validation_few_shot_metrics.json")
    repeated = load_json(DOCS / "test_repeat_metrics.json")

    hashes = {split: canonical_csv_hash(DATA / f"{split}.csv") for split in SIZES}
    for split, value in hashes.items():
        if value != passport["canonical_sha256"][f"{split}.csv"]:
            raise ValueError(f"{split}.csv не совпадает с паспортом")
    if canonical_csv_hash(DOCS / "data_review_log.csv") != passport["canonical_sha256"]["data_review_log.csv"]:
        raise ValueError("Журнал проверки не совпадает с паспортом")

    inputs = {"train": hashes["train"], "validation": hashes["val"]}
    if baseline["canonical_input_sha256"] != inputs:
        raise ValueError("Метрики baseline относятся к другим данным")

    model_path = ROOT / "models/baseline_tfidf_lr.joblib"
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if baseline["model_sha256"] != model_sha:
        raise ValueError("Модель baseline не совпадает с её метриками")

    context = repeated["context"]
    if context["data_sha256"] != hashes or context["baseline_model_sha256"] != model_sha:
        raise ValueError("Тестовые предсказания относятся к другим данным или baseline")

    qwen_code = ROOT / "app/ml/qwen_model.py"
    examples = DOCS / "qwen_few_shot_examples.json"
    if hashlib.sha256(qwen_code.read_bytes()).hexdigest() != context["qwen_model_code_sha256"]:
        raise ValueError("Код Qwen отличается от использованного в тестовой оценке")
    if hashlib.sha256(examples.read_bytes()).hexdigest() != context["few_shot_examples_sha256"]:
        raise ValueError("Few-shot примеры отличаются от тестовой оценки")

    for name, result in (("zero-shot", zero), ("few-shot", few)):
        if result["canonical_input_sha256"] != inputs or result["mode"] != name:
            raise ValueError(f"Метрики {name} относятся к другим данным или режиму")
        if result["model_revision"] != context["qwen_revision"]:
            raise ValueError(f"Ревизия модели {name} отличается от тестовой оценки")

    return {
        "val": {
            "baseline": baseline["metrics"],
            "Qwen zero-shot": zero,
            "Qwen few-shot": few,
        },
        "test": {
            "baseline": repeated["baseline"],
            "Qwen few-shot": repeated["qwen_few_shot"],
        },
    }


def main():
    references = verify_context()
    data = source_data()
    all_predictions = predictions(data)
    payload = {
        "method": "Post-hoc descriptive subgroup evaluation of frozen predictions; no retraining or new inference",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "length_definition": "len(text.strip()), characters including spaces",
        "length_buckets": list(LENGTH_BUCKETS),
        "macro_policy": "Macro over labels actually present as ground truth within subgroup; missing classes listed; zero_division=0",
        "datasets": {},
    }
    report = [
        "# Дополнительный этап 1: качество моделей по подгруппам", "",
        "**Исполнитель: ML-инженер.** Анализ только ранее зафиксированных предсказаний; ",
        "при подготовке этого отчёта модели не запускались; baseline была переобучена на train после предыдущего анализа test.", "",
        "Для validation сравниваются baseline, Qwen zero-shot и Qwen few-shot; ",
        "для test — baseline и Qwen few-shot из повторной оценки. Test уже использовался ранее; значения вычислены по сохранённым CSV.", "",
        "## Методика", "",
        "Группы: бренд, длина (`≤80`, `81–120`, `>120` символов), имитируемый источник публикации, "
        "исторический метод первичной проверки метки. Для каждого среза приведены размер, число исходных сценариев, "
        "количество ошибок и Macro F1 / Accuracy / Macro Precision.", "",
        "**Важно:** Macro F1 для подгруппы усредняется только по классам, "
        "которые представлены *истинными* метками в этой подгруппе. "
        "При отсутствии классов такое значение нельзя напрямую сопоставлять с общей Macro F1 по трём классам; "
        "число присутствующих классов показано в таблицах.", "",
    ]
    print("=== ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ КАЧЕСТВА ПО ПОДГРУППАМ ===")
    for split in ("val", "test"):
        original = data[split]
        preds = all_predictions[split]
        all_ids = sorted(original)
        summary = {model: quality(all_ids, original, p) for model, p in preds.items()}
        for model, actual in summary.items():
            expected = references[split][model]
            for key in ("accuracy", "macro_f1"):
                if abs(actual[key] - float(expected[key])) > 0.000001:
                    raise ValueError(f"{split} / {model}: {key} не совпадает с метриками")
        payload["datasets"][split] = {"total": len(all_ids), "overall": summary, "subgroups": {}}
        report += [f"## {split.upper()} — общая оценка", ""]
        report += markdown_table(["Модель", "n", "Групп", "Ошибок", "Macro F1", "Accuracy", "Macro Precision"], [
            (model, s["n"], s["groups"], s["errors"], f'{s["macro_f1"]:.4f}',
             f'{s["accuracy"]:.4f}', f'{s["macro_precision"]:.4f}') for model, s in summary.items()
        ])
        report.append("")
        print(f"{split}: " + "; ".join(f'{m} F1={s["macro_f1"]:.4f}, errors={s["errors"]}' for m, s in summary.items()))
        for dimension, heading in (("brand", "Бренд"), ("length", "Длина сообщения"),
                                   ("source", "Синтетический источник"),
                                   ("review_method", "Исторический метод первичной проверки")):
            index = defaultdict(list)
            for ident in all_ids:
                index[subgroup_key(original[ident], dimension)].append(ident)
            if dimension == "brand":
                keys = [key for key in BRANDS if key in index]
            elif dimension == "length":
                keys = [key for key in LENGTH_BUCKETS if key in index]
            elif dimension == "review_method":
                keys = [key for key in REVIEW_ORDER if key in index] + sorted(set(index) - set(REVIEW_ORDER))
            else:
                keys = sorted(index)
            payload["datasets"][split]["subgroups"][dimension] = {}
            display = []
            for key in keys:
                ids = index[key]
                metrics = {model: quality(ids, original, p) for model, p in preds.items()}
                payload["datasets"][split]["subgroups"][dimension][key] = metrics
                for model, stats in metrics.items():
                    display.append((key, model, stats["n"], stats["groups"],
                                    "/".join(f'{k}:{stats["support"].get(k,0)}' for k in LABELS),
                                    len(stats["labels_present"]), stats["errors"],
                                    f'{stats["macro_f1"]:.4f}', f'{stats["accuracy"]:.4f}',
                                    f'{stats["macro_precision"]:.4f}'))
            report += [f"### {heading}", ""]
            report += markdown_table(["Подгруппа", "Модель", "n", "Групп", "N/Neu/P", "Классов", "Ошибок", "Macro F1", "Accuracy", "Macro Precision"], display)
            report.append("")
    report += [
        "## Как интерпретировать эти результаты", "",
        "- Одна запись не равна независимому случаю: пять вариантов одного сценария связаны, "
        "а размеры отдельных подгрупп могут быть существенно меньше 180.",
        "- Подгруппы имеют разный баланс классов, поэтому их абсолютные показатели не являются чистым эффектом бренда, длины или источника.",
        "- Источники публикаций синтетические; нельзя переносить различия между платформами на реальные социальные сети.",
        "- Поле `review_method` отражает первоначальную проверку. Все сообщения прошли ручную проверку; для 579 исходные метки были видны. "
        "Модели нельзя переоценивать из-за возможного шума разметки.",
        "- Test уже использовался ранее, текущая оценка повторная. Анализ подгрупп — только описательный; "
        "не используйте его для изменения моделей, порогов и Few-shot примеров.", "",
    ]
    DOCS.mkdir(parents=True, exist_ok=True)
    output_md = DOCS / "model_subgroups_quality_report.md"
    output_json = DOCS / "model_subgroups_quality_stats.json"
    output_md.write_text("\n".join(report), encoding="utf-8")
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт: {output_md.relative_to(ROOT)}")
    print(f"Статистика: {output_json.relative_to(ROOT)}")
    print("Предсказания, метки и модели не изменены.")


if __name__ == "__main__":
    main()
