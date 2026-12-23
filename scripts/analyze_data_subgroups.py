#!/usr/bin/env python3
"""Дополнительный анализ состава итогового синтетического датасета.

Исполнитель: инженер данных. Запуск из корня репозитория:
    python3 scripts/analyze_data_subgroups.py --check
    python3 scripts/analyze_data_subgroups.py --run

Не меняет исходные CSV и не обучает модели.
Файлы результата:
    docs/data_subgroups_report.md
    docs/data_subgroups_stats.json

Границы длины текста фиксированы заранее и должны использоваться
без изменений при анализе качества моделей по подгруппам.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
    path = DATA / f"{split}.csv"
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


def load_canonical(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields:
            raise ValueError(f"Нет заголовка: {path}")
        rows = list(reader)
    payload = [fields, [[row[field] for field in fields] for row in rows]]
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    return fields, rows, digest


def verify_context(partition):
    passport = json.loads((DOCS / 'dataset_passport.json').read_text(encoding='utf-8'))
    hashes = passport['canonical_sha256']
    for split in SPLITS:
        _, _, digest = load_canonical(DATA / f'{split}.csv')
        if digest != hashes[f'{split}.csv']:
            raise ValueError(f'Хеш {split}.csv не совпадает с паспортом')
    fields, all_rows, digest = load_canonical(DATA / 'brand_sentiment.csv')
    if digest != hashes['brand_sentiment.csv']:
        raise ValueError('Хеш общего набора не совпадает с паспортом')
    parts = {r['id']: r for rows in partition.values() for r in rows}
    if len(all_rows) != len(parts) or len({r['id'] for r in all_rows}) != len(all_rows):
        raise ValueError('Состав общего набора и выборок не совпадает')
    for row in all_rows:
        part = parts.get(row['id'])
        if part is None or any(row[k] != part.get(k) for k in fields):
            raise ValueError(f"Строка общего набора отличается от выборки: {row['id']}")
    _, review, digest = load_canonical(DOCS / 'data_review_log.csv')
    if digest != hashes['data_review_log.csv']:
        raise ValueError('Хеш журнала проверки не совпадает с паспортом')
    reviewed_ids = [r['id'] for r in review]
    historical_auto_ids = {r['id'] for r in parts.values() if r['review_method'] == 'automatic_screening_only'}
    if len(review) != 579 or len(set(reviewed_ids)) != 579 or set(reviewed_ids) != historical_auto_ids:
        raise ValueError('Журнал не покрывает все 579 первоначально проверенных автоматически записей')
    for r in review:
        row = parts[r['id']]
        if (r['split'] != row['split'] or r['brand'] != row['brand']
                or r['confirmed_sentiment'] != row['sentiment']
                or r['review_type'] != 'manual_confirmation_original_label_visible'):
            raise ValueError(f"Некорректная запись журнала проверки: {r['id']}")
    return {'historically_human_reviewed': len(parts) - len(review),
            'subsequent_manual_confirmation_visible_labels': len(review),
            'total_manually_reviewed': len(parts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='Проверить источники без записи файлов')
    group.add_argument('--run', action='store_true', help='Обновить отчёт и статистику')
    args = parser.parse_args()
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

    review_info = verify_context(partition)

    stats = {
        "dataset": "brand_sentiment.csv / train.csv + val.csv + test.csv",
        "review_method_is_historical": True,
        "manual_review": review_info,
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

    lines += ["## Исторический способ проверки и последующее подтверждение", "",
             "Поле `review_method` отражает первоначальную проверку, а не текущий "
             "итоговый статус. По нему 621 сообщение было проверено вручную; "
             "остальные 579 прошли последующую ручную проверку при видимых исходных метках. "
             "Итого вручную проверено 1200 сообщений. Это не слепая разметка; "
             "структурные проверки не доказывают правильность каждой метки.", ""]
    lines.extend(markdown_table(
        ["Исторический способ", "Записей", "% от датасета", "Negative", "Neutral", "Positive"],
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
    print(f"Проверка источников: {len(full)} сообщений / {len(group_counts)} групп")
    print(f"Ручная проверка: исторически {review_info['historically_human_reviewed']}; "
          f"позже подтверждено {review_info['subsequent_manual_confirmation_visible_labels']}")
    if args.check:
        print('Проверка завершена; файлы не изменены.')
        return
    DOCS.mkdir(parents=True, exist_ok=True)
    report_path = DOCS / "data_subgroups_report.md"
    json_path = DOCS / "data_subgroups_stats.json"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ ПОДГРУПП ДАННЫХ ===")
    print(f"Сообщений: {len(full)}; групп: {len(group_counts)}; пересечений групп: 0")
    print("Разбиение: train 840 / val 180 / test 180")
    print(f"Исторический способ проверки: {stats['overall']['review_method']}")
    print(f"Длина текстов: {stats['overall']['length_buckets']}")
    print(f"Источники: {stats['overall']['sources']}")
    print("Созданы: docs/data_subgroups_report.md, docs/data_subgroups_stats.json")
    print("Итоговые CSV не изменены; модели не запускались.")


if __name__ == "__main__":
    main()
