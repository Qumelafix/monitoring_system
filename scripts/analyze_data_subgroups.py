#!/usr/bin/env python3
"""Дополнительный анализ состава итогового синтетического датасета.

Исполнитель: инженер данных. Запуск из корня репозитория:
    python3 scripts/analyze_data_subgroups.py

Не меняет исходные CSV и не обучает модели.
Файлы результата:
    docs/data_subgroups_report.md
    docs/data_subgroups_stats.json

Границы длины текста фиксированы заранее и должны использоваться
без изменений при анализе качества моделей по подгруппам.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
SPLITS = {"train": 840, "val": 180, "test": 180}
REQUIRED = {"id", "group_id", "brand", "sentiment", "text", "source", "review_method", "split"}
LABELS = ("negative", "neutral", "positive")
BRANDS = ("Apple", "Samsung", "Xiaomi", "Huawei")
LENGTH_BUCKETS = ("short_<=80", "medium_81-120", "long_>120")
REVIEW_STATUSES = ("human_reviewed_seed", "human_reviewed_variant", "automatic_screening_only")


def length_bucket(value: str) -> str:
    size = len(value.strip())
    if size <= 80:
        return LENGTH_BUCKETS[0]
    if size <= 120:
        return LENGTH_BUCKETS[1]
    return LENGTH_BUCKETS[2]


def read_one(split: str, expected: int) -> list[dict[str, str]]:
    path = DATA / f"{split}_final.csv"
    if not path.is_file():
        raise SystemExit(f"Не найден файл: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Отсутствуют обязательные столбцы {path.name}: {sorted(missing)}")
        rows = list(reader)
    if len(rows) != expected:
        raise SystemExit(f"Ожидалось {expected} сообщений в {path.name}, получено {len(rows)}")
    for row in rows:
        row["_split"] = split
        for k in REQUIRED:
            if row[k] is None or not str(row[k]).strip():
                raise SystemExit(f"Пустое поле {k} в {path.name}, id={row.get('id')}")
        if row["split"] != split:
            raise SystemExit(f"Неверное значение split у {row['id']}: {row['split']}")
        if row["sentiment"] not in LABELS:
            raise SystemExit(f"Неизвестный класс у {row['id']}: {row['sentiment']}")
        if row["brand"] not in BRANDS:
            raise SystemExit(f"Неизвестный бренд у {row['id']}: {row['brand']}")
        if row["review_method"] not in REVIEW_STATUSES:
            raise SystemExit(f"Неизвестный статус проверки у {row['id']}: {row['review_method']}")
        row["_length_chars"] = len(row["text"].strip())
        row["_length_words"] = len(re.findall(r"\S+", row["text"].strip()))
        row["_length_bucket"] = length_bucket(row["text"])
    return rows


def counter(rows: list[dict[str, str]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(row[key] for row in rows).items(), key=lambda item: str(item[0])))


def cross(rows: list[dict[str, str]], by: str, target: str,
          categories: tuple[str, ...] | None = None) -> dict[str, dict[str, int]]:
    names = categories or tuple(sorted({r[by] for r in rows}))
    return {name: {lab: sum(r[by] == name and r[target] == lab for r in rows)
                   for lab in LABELS} for name in names}


def markdown_table(headers: list[str], records: list[list[object]]) -> list[str]:
    escape = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(headers) + " |",
            "|" + "|".join("---" for _ in headers) + "|",
            *("| " + " | ".join(escape(c) for c in row) + " |" for row in records), ""]


def summary(rows: list[dict[str, str]]) -> dict:
    lengths = [r["_length_chars"] for r in rows]
    return {
        "messages": len(rows),
        "groups": len({r["group_id"] for r in rows}),
        "labels": counter(rows, "sentiment"),
        "brands": counter(rows, "brand"),
        "sources": counter(rows, "source"),
        "review_method": counter(rows, "review_method"),
        "length_buckets": counter(rows, "_length_bucket"),
        "length_chars": {"min": min(lengths), "max": max(lengths),
                         "mean": round(sum(lengths) / len(lengths), 2)},
    }


def main() -> None:
    partition = {split: read_one(split, expected) for split, expected in SPLITS.items()}
    full = [r for split in SPLITS for r in partition[split]]
    ids = [r["id"] for r in full]
    if len(ids) != len(set(ids)):
        raise SystemExit("В train/val/test есть повторяющиеся ID")
    groups = {part: {r["group_id"] for r in rows} for part, rows in partition.items()}
    for first in SPLITS:
        for second in SPLITS:
            if first < second and groups[first] & groups[second]:
                raise SystemExit(f"Пересекаются group_id: {first} / {second}")
    group_counts = Counter(r["group_id"] for r in full)
    not_five = {group: count for group, count in group_counts.items() if count != 5}
    if not_five:
        raise SystemExit(f"У некоторых групп не по 5 сообщений: {list(not_five.items())[:5]}")

    stats = {
        "dataset": "brand_sentiment_final / train_final + val_final + test_final",
        "analysis_type": "dataset_composition_by_subgroup (без метрик моделей)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "length_buckets_chars": ["<=80", "81..120", ">120"],
        "text_length_definition": "len(text.strip()) — число символов, включая пробелы",
        "overall": summary(full),
        "by_split": {split: summary(rows) for split, rows in partition.items()},
        "by_brand_and_label": cross(full, "brand", "sentiment", BRANDS),
        "by_review_status_and_label": cross(full, "review_method", "sentiment", REVIEW_STATUSES),
        "by_length_bucket_and_label": cross(full, "_length_bucket", "sentiment", LENGTH_BUCKETS),
        "by_source_and_label": cross(full, "source", "sentiment"),
        "group_overlap_count": 0,
        "rows_per_group": 5,
    }
    lines = [
        "# Дополнительный анализ качества входных данных: состав подгрупп",
        "",
        "**Исполнитель:** инженер данных. **Данные:** итоговые train/val/test, без изменения меток.",
        "",
        "## Объём и корректность разделения",
        "",
        "Все три выборки проверены: пересечения ID и group_id отсутствуют. "
        "Каждый исходный сценарий представлен пятью сообщениями.",
        "",
    ]
    lines.extend(markdown_table(
        ["Выборка", "Сообщений", "Групп", "Negative", "Neutral", "Positive"],
        [[split, stats["by_split"][split]["messages"], stats["by_split"][split]["groups"],
          *(stats["by_split"][split]["labels"].get(label, 0) for label in LABELS)]
         for split in SPLITS] +
        [["Итого", len(full), len(group_counts), *(stats["overall"]["labels"].get(lab, 0)
                                                for lab in LABELS)]]))

    lines += ["## Распределение по брендам и тональности", ""]
    lines.extend(markdown_table(
        ["Бренд", "Negative", "Neutral", "Positive", "Всего"],
        [[brand, *(stats["by_brand_and_label"][brand][lab] for lab in LABELS),
          sum(stats["by_brand_and_label"][brand].values())] for brand in BRANDS]))

    lines += ["## Способ проверки меток", "",
             "Ручная проверка и автоматический скрининг — разные уровни доверия; "
             "автоскрининг не подтверждает правильность всех меток.", ""]
    lines.extend(markdown_table(
        ["Статус", "Записей", "% от датасета", "Negative", "Neutral", "Positive"],
        [[status, stats["overall"]["review_method"].get(status, 0),
          f"{stats['overall']['review_method'].get(status, 0)/len(full)*100:.1f}%",
          *(stats["by_review_status_and_label"][status][lab] for lab in LABELS)]
         for status in REVIEW_STATUSES]))

    lines += ["## Длина текстов (в символах)", "",
             "Границы подгрупп фиксированы до анализа качества моделей: "
             "короткие ≤80, средние 81–120, длинные >120. "
             "Символы считаются вместе с пробелами после strip().", "",
             f"Минимум: {min(r['_length_chars'] for r in full)}, максимум: "
             f"{max(r['_length_chars'] for r in full)}, средняя длина: "
             f"{stats['overall']['length_chars']['mean']}.", ""]
    lines.extend(markdown_table(
        ["Длина", "Записей", "Negative", "Neutral", "Positive"],
        [[name, stats["overall"]["length_buckets"].get(name, 0),
          *(stats["by_length_bucket_and_label"][name][lab] for lab in LABELS)]
         for name in LENGTH_BUCKETS]))

    lines += ["## Источники (синтетические)", "",
             "Поле `source` имитирует источник публикации и не является "
             "доказательством сбора реальных сообщений.", ""]
    lines.extend(markdown_table(
        ["Источник", "Записей", "Negative", "Neutral", "Positive"],
        [[name, stats["overall"]["sources"][name],
          *(stats["by_source_and_label"][name][lab] for lab in LABELS)]
         for name in stats["overall"]["sources"]]))

    lines += ["## Что это исследование показывает и чего не показывает", "",
             "- Показывает состав набора и различия между подгруппами.",
             "- Не измеряет качество классификации моделей: это отдельная задача ML-инженера.",
             "- Не проверяет устойчивость к опечаткам, шуму и нетипичным фразам: "
             "для этого требуется отдельный контролируемый эксперимент.",
             "- Из-за пяти связанных вариантов на сценарий количества сообщений не "
             "равны числу независимых наблюдений.", ""]
    DOCS.mkdir(parents=True, exist_ok=True)
    report_path = DOCS / "data_subgroups_report.md"
    json_path = DOCS / "data_subgroups_stats.json"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ ПОДГРУПП ДАННЫХ ===")
    print(f"Сообщений: {len(full)}; групп: {len(group_counts)}; пересечений групп: 0")
    print("Разбиение: train 840 / val 180 / test 180")
    print(f"Проверка меток: {stats['overall']['review_method']}")
    print(f"Длина текстов: {stats['overall']['length_buckets']}")
    print(f"Источники: {stats['overall']['sources']}")
    print("Созданы: docs/data_subgroups_report.md, docs/data_subgroups_stats.json")
    print("Итоговые CSV не изменены; модели не запускались.")


if __name__ == "__main__":
    main()
