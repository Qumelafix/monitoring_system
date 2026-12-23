#!/usr/bin/env python3
"""Финальный EDA синтетического датасета брендов.

Запуск из корня проекта monitoring_system:
    python3 scripts/eda_final.py

Только читает data/processed/*_final.csv и создаёт:
    docs/eda_report_final.md
    docs/eda_stats_final.json
    docs/figures/eda_*.png (если установлен matplotlib)

Остановка при нарушении целостности данных, разбиения или повторяющихся текстах.
"""

import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median

DATA = Path("data/processed")
DOCS = Path("docs")
FIGURES = DOCS / "figures"
SPLITS = ("train", "val", "test")
BRANDS = ("Apple", "Samsung", "Xiaomi", "Huawei")
LABELS = ("negative", "neutral", "positive")
COLUMNS = {
    "id", "created_at", "source", "brand", "text", "sentiment",
    "group_id", "scenario_type", "variant_index", "review_status",
    "review_method", "split", "original_sentiment", "text_was_corrected",
    "label_was_corrected",
}


def load_csv(path):
    if not path.is_file():
        raise ValueError(f"Не найден файл: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"В {path} отсутствуют столбцы: {sorted(missing)}")
        return list(reader)


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def normalize(text):
    return " ".join(text.casefold().split())


def normalize_loosely(text):
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def pct(count, total):
    return round(100 * count / total, 2) if total else 0.0


def quantile(numbers, fraction):
    vals = sorted(numbers)
    position = (len(vals) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return round(vals[low] + (position - low) * (vals[high] - vals[low]), 1)


def distribution(rows, key):
    c = Counter(row[key] for row in rows)
    return dict(sorted(c.items()))


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def build_charts(all_rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ["matplotlib не установлен — графики пропущены; числовой EDA сохранён."]

    FIGURES.mkdir(parents=True, exist_ok=True)
    artifacts = []

    counts = Counter(row["sentiment"] for row in all_rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(LABELS, [counts[x] for x in LABELS])
    ax.bar_label(bars)
    ax.set_ylabel("Количество сообщений")
    ax.set_title("Распределение по тональности")
    ax.set_ylim(0, max(counts.values()) * 1.18)
    fig.tight_layout()
    path = FIGURES / "eda_sentiment_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    artifacts.append(str(path))

    xs = list(range(len(BRANDS)))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, label in enumerate(LABELS):
        vals = [sum(r["brand"] == b and r["sentiment"] == label for r in all_rows) for b in BRANDS]
        ax.bar([x + (i - 1) * width for x in xs], vals, width, label=label)
    ax.set_xticks(xs, BRANDS)
    ax.set_ylabel("Количество сообщений")
    ax.set_title("Тональность по брендам")
    ax.legend()
    fig.tight_layout()
    path = FIGURES / "eda_brand_sentiment.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    artifacts.append(str(path))

    lengths = [len(r["text"]) for r in all_rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths, bins=28)
    ax.set_xlabel("Длина сообщения, символов")
    ax.set_ylabel("Частота")
    ax.set_title("Распределение длины сообщений")
    fig.tight_layout()
    path = FIGURES / "eda_text_lengths.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    artifacts.append(str(path))
    return artifacts


def main():
    full = load_csv(DATA / "brand_sentiment_final.csv")
    split_files = {name: load_csv(DATA / f"{name}_final.csv") for name in SPLITS}
    expected_sizes = {"train": 840, "val": 180, "test": 180}
    expected_groups = {"train": 168, "val": 36, "test": 36}
    expect(len(full) == 1200, f"Ожидалось 1200 записей, найдено {len(full)}")

    id_map = {}
    group_map = defaultdict(list)
    empty_counts = Counter()
    strict_seen = {}
    loose_seen = {}
    n_dupes = n_punctuation = 0
    without_literal_brand = []
    for r in full:
        rid = r["id"]
        expect(rid and rid not in id_map, f"Пустой или повторяющийся ID: {rid!r}")
        id_map[rid] = r
        expect(r["brand"] in BRANDS, f"Недопустимый бренд в {rid}")
        expect(r["sentiment"] in LABELS, f"Недопустимая тональность в {rid}")
        expect(r["original_sentiment"] in LABELS, f"Недопустимая оригинальная метка в {rid}")
        expect(r["split"] in SPLITS, f"Недопустимый split в {rid}")
        expect(r["review_method"] in {
            "human_reviewed_seed", "human_reviewed_variant", "automatic_screening_only"
        }, f"Недопустимый review_method в {rid}")
        expect(r["text_was_corrected"] in {"0", "1"} and
               r["label_was_corrected"] in {"0", "1"}, f"Ошибка признаков правок в {rid}")
        for field in ("id", "created_at", "source", "brand", "text", "sentiment", "group_id"):
            if not r[field].strip():
                empty_counts[field] += 1
        try:
            datetime.fromisoformat(r["created_at"])
        except ValueError:
            raise ValueError(f"Некорректная дата публикации: {rid}")
        expect(re.fullmatch(r"scenario_\d{3}", r["group_id"]) is not None,
               f"Ошибка group_id в {rid}")
        expect(r["variant_index"] in {"0", "1", "2", "3", "4"}, f"Ошибка варианта в {rid}")
        group_map[r["group_id"]].append(r)
        norm_text = normalize(r["text"])
        if norm_text in strict_seen:
            n_dupes += 1
        else:
            strict_seen[norm_text] = rid
        punctuation_free = normalize_loosely(r["text"])
        if punctuation_free in loose_seen:
            n_punctuation += 1
        else:
            loose_seen[punctuation_free] = rid
        if not re.search(r"(?<!\w)" + re.escape(r["brand"]) + r"(?!\w)", r["text"], re.I):
            without_literal_brand.append(rid)

    expect(len(group_map) == 240, "Нужно ровно 240 групп сценариев")
    for group, rows in group_map.items():
        expect(len(rows) == 5 and {r["variant_index"] for r in rows} == {"0", "1", "2", "3", "4"},
               f"Нарушена структура группы {group}")
        expect(len({r["brand"] for r in rows}) == 1, f"В одной группе разные бренды: {group}")
        expect(len({r["split"] for r in rows}) == 1, f"Утечка группы между выборками: {group}")
    expect(not empty_counts, f"Найдены обязательные пустые значения: {dict(empty_counts)}")
    expect(n_dupes == 0 and n_punctuation == 0,
           f"Найдены повторы: точные={n_dupes}, без учёта пунктуации={n_punctuation}")

    assigned_ids = set()
    subset_groups = {}
    for split, records in split_files.items():
        expect(len(records) == expected_sizes[split], f"Неправильный объём {split}: {len(records)}")
        subset_groups[split] = {r["group_id"] for r in records}
        expect(len(subset_groups[split]) == expected_groups[split],
               f"Неправильное число групп {split}")
        for r in records:
            rid = r["id"]
            expect(rid not in assigned_ids, f"ID продублирован между выборками: {rid}")
            assigned_ids.add(rid)
            expect(rid in id_map and id_map[rid] == r, f"Несоответствие full и {split}: {rid}")
            expect(r["split"] == split, f"Неверная метка split для {rid}")
    expect(assigned_ids == set(id_map), "Не все ID представлены в train/val/test")
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            expect(not (subset_groups[a] & subset_groups[b]), f"Утечка групп: {a}/{b}")

    review_counter = Counter(r["review_method"] for r in full)
    expect(review_counter == {"human_reviewed_seed": 240, "human_reviewed_variant": 381,
                              "automatic_screening_only": 579},
           f"Неожиданный статус проверки: {dict(review_counter)}")
    n_text_corrections = sum(r["text_was_corrected"] == "1" for r in full)
    n_label_corrections = sum(r["label_was_corrected"] == "1" for r in full)
    expect(n_text_corrections == 249 and n_label_corrections == 10,
           f"Неожиданные правки текста/меток: {n_text_corrections}/{n_label_corrections}")

    lengths = [len(r["text"]) for r in full]
    word_counts = [len(r["text"].split()) for r in full]
    labels = Counter(r["sentiment"] for r in full)
    brands = Counter(r["brand"] for r in full)
    counts_by_brand = {brand: {label: sum(r["brand"] == brand and r["sentiment"] == label for r in full)
                               for label in LABELS} for brand in BRANDS}
    sample_stats = {
        "rows": len(full),
        "groups": len(group_map),
        "sentiment_distribution": {lab: labels[lab] for lab in LABELS},
        "brand_distribution": {brand: brands[brand] for brand in BRANDS},
        "brand_sentiment_distribution": counts_by_brand,
        "source_distribution": distribution(full, "source"),
        "scenario_type_distribution": distribution(full, "scenario_type"),
        "review_method_distribution": distribution(full, "review_method"),
        "text_corrections": n_text_corrections,
        "label_corrections": n_label_corrections,
        "missing_required": dict(empty_counts),
        "exact_duplicates": n_dupes,
        "punctuation_insensitive_duplicates": n_punctuation,
        "without_literal_brand": without_literal_brand,
        "text_length_chars": {
            "min": min(lengths), "max": max(lengths), "mean": round(mean(lengths), 1),
            "median": round(median(lengths), 1), "p05": quantile(lengths, 0.05),
            "p95": quantile(lengths, 0.95),
        },
        "text_length_words": {
            "min": min(word_counts), "max": max(word_counts), "mean": round(mean(word_counts), 1),
            "median": round(median(word_counts), 1),
        },
        "splits": {
            split: {
                "rows": len(records),
                "groups": len(subset_groups[split]),
                "sentiment_distribution": distribution(records, "sentiment"),
                "brand_distribution": distribution(records, "brand"),
                "review_method_distribution": distribution(records, "review_method"),
            } for split, records in split_files.items()
        },
        "all_csv_content_matches": True,
        "group_overlap_between_splits": False,
        "synthetic_data": True,
        "validation_note": "Структурные проверки не доказывают правильность смысловых меток.",
    }

    # Графики необязательны для успешного запуска; числовые отчёты всегда сохраняются.
    charts = build_charts(full)
    sample_stats["charts"] = charts
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "eda_stats_final.json").write_text(
        json.dumps(sample_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Разведочный анализ итогового набора данных (EDA)",
        "",
        "## 1. Источник и формирование данных",
        "",
        "Набор содержит 1200 синтетических русскоязычных сообщений о брендах Apple, Samsung, Xiaomi и Huawei. "
        "Он построен из 240 вручную проверенных исходных сценариев и четырёх вариантов Gemma 3 4B на каждый сценарий. "
        "Платформы (`source`) и даты (`created_at`) смоделированы, а не получены из реальных социальных сетей. "
        "Эти данные не являются репрезентативной выборкой пользовательских публикаций.",
        "",
        "## 2. Объём, полнота, дубликаты",
        "",
        md_table(["Показатель", "Значение"], [
            ("Количество сообщений", len(full)),
            ("Количество групп сценариев", len(group_map)),
            ("Обязательные пустые значения", sum(empty_counts.values())),
            ("Точные дубликаты текста", n_dupes),
            ("Дубликаты без учёта пунктуации", n_punctuation),
            ("Без буквального написания бренда", len(without_literal_brand)),
            ("Исправлено текстов", n_text_corrections),
            ("Изменено меток", n_label_corrections),
        ]),
        "",
        "Отсутствие буквального названия бренда не всегда ошибка: в ряде сообщений присутствуют названия "
        "его продуктов. Такие случаи требуют контекстной интерпретации. ID: " +
        (", ".join(f"`{x}`" for x in without_literal_brand) if without_literal_brand else "нет") + ".",
        "",
        "## 3. Распределение по тональности и брендам",
        "",
        md_table(["Метка", "Количество", "Доля, %"], [
            (label, labels[label], pct(labels[label], len(full))) for label in LABELS
        ]),
        "",
        md_table(["Бренд"] + list(LABELS) + ["Всего"], [
            [brand] + [counts_by_brand[brand][label] for label in LABELS] + [brands[brand]]
            for brand in BRANDS
        ]),
        "",
        "## 4. Длины текстов",
        "",
        md_table(["Показатель", "Символов", "Слов (по пробелам)"], [
            ("Минимум", min(lengths), min(word_counts)),
            ("Среднее", round(mean(lengths), 1), round(mean(word_counts), 1)),
            ("Медиана", round(median(lengths), 1), round(median(word_counts), 1)),
            ("Максимум", max(lengths), max(word_counts)),
        ]),
        "",
        "Для длины текста в символах 5-й и 95-й процентили: "
        f"{quantile(lengths, .05)} и {quantile(lengths, .95)}.",
        "",
        "## 5. Распределение по синтетическим источникам",
        "",
        md_table(["Источник", "Сообщений"], sorted(Counter(
            r["source"] for r in full).items())),
        "",
        "## 6. Разделение на выборки и защита от утечек",
        "",
        "Разбиение выполнено детерминированно (seed = 42), **по `group_id`**, с исходной стратой "
        "(бренд × исходная тональность сценария). Все пять вариантов сценария остаются в одной выборке. "
        "После ручной корректировки отдельных меток окончательные пропорции классов могут "
        "немного отличаться от исходных.",
        "",
        md_table(["Выборка", "Сообщений", "Групп", "negative", "neutral", "positive"], [
            [split, len(split_files[split]), len(subset_groups[split])] + [
                sum(r["sentiment"] == lab for r in split_files[split]) for lab in LABELS
            ] for split in SPLITS
        ]),
        "",
        "Проверено: ID не пересекаются; все записи выборок совпадают с общим CSV; "
        "группы сценариев между train/val/test не пересекаются; дубликатов, игнорирующих "
        "пунктуацию, нет. Отложенный `test_final.csv` нельзя использовать для "
        "настройки модели, признаков или промптов.",
        "",
        "## 7. История проверки данных",
        "",
        md_table(["Метод", "Сообщений"], [
            ("Исходные сценарии: ручная проверка", review_counter["human_reviewed_seed"]),
            ("Перефразирования: ручная проверка", review_counter["human_reviewed_variant"]),
            ("Перефразирования: только автоматический скрининг", review_counter["automatic_screening_only"]),
        ]),
        "",
        "## 8. Ограничения и возможные риски",
        "",
        "1. Синтетические сообщения могут быть стилистически похожими, содержать неестественные конструкции "
        "и не отражать частоты реальных отзывов.",
        "2. 579 сообщений не проходили ручную смысловую проверку; автоматические правила не гарантируют "
        "правильность целевой метки.",
        "3. Отсутствие буквальных повторов и групповых пересечений не исключает семантически "
        "близких сообщений между разными группами.",
        "4. Высокие метрики на данном наборе не означают аналогичного качества на реальных соцсетях; "
        "для оценки обобщения нужна независимая внешняя выборка.",
        "5. Подготовка и ручная корректировка данных выполнены до разбиения; после фиксации выборок "
        "не следует пересматривать тестовые примеры исходя из результатов модели.",
        "",
        "## 9. Графики",
        "",
    ]
    if charts and charts[0].endswith(".png"):
        for path in charts:
            lines.append(f"![{Path(path).stem}]({Path(path).relative_to(DOCS).as_posix()})")
            lines.append("")
    else:
        lines.extend(charts)
        lines.append("")
    lines.extend([
        "## 10. Итог",
        "",
        "Проведены структурная валидация, анализ полноты и дубликатов, "
        "анализ тональности, брендов, длины сообщений и синтетических источников, "
        "проверка разбиения на выборки. Датасет подходит для постановки воспроизводимого "
        "эксперимента по сравнению TF-IDF + Logistic Regression с Zero-shot/Few-shot LLM. "
        "Полученные показатели качества следует трактовать в свете указанных ограничений.",
        "",
    ])
    (DOCS / "eda_report_final.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n=== ФИНАЛЬНЫЙ EDA: ПРОВЕРКИ ПРОЙДЕНЫ ===")
    print(f"Всего сообщений: {len(full)}; групп: {len(group_map)}")
    print("Распределение классов:", dict(labels))
    print("Пустых обязательных полей: 0; дублей: 0")
    print("Train / Val / Test:", "/".join(str(len(split_files[k])) for k in SPLITS))
    print("Пересечение групп между выборками: 0")
    print("Ручной контроль: 621; автоматический скрининг: 579")
    print("Сохранено: docs/eda_report_final.md и docs/eda_stats_final.json")
    print("Графики:", ", ".join(charts))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print("ОШИБКА EDA:", error)
        raise SystemExit(1)
