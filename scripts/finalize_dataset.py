#!/usr/bin/env python3
"""Собирает финальный датасет из черновика Gemma и очереди ручной проверки.

Запускать из корня monitoring_system:
    python3 scripts/finalize_dataset.py

Входы:
    data/raw/synthetic_brand_reviews_draft_v2.csv
    data/processed/dataset_review_queue.csv

Выходы (не перезаписывают старые train.csv/val.csv/test.csv):
    data/processed/brand_sentiment_final.csv
    data/processed/train_final.csv
    data/processed/val_final.csv
    data/processed/test_final.csv
    docs/dataset_passport_final.json

Известные ограничения: 579 вариантов приняты по автоматическому скринингу,
а не вручную; потенциальные неточные метки в них могут сохраняться.
"""

import csv
import json
import os
import random
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DRAFT = Path("data/raw/synthetic_brand_reviews_draft_v2.csv")
QUEUE = Path("data/processed/dataset_review_queue.csv")
OUTPUT = Path("data/processed")
DOCS = Path("docs")
SEED = 42
BRANDS = ("Apple", "Samsung", "Xiaomi", "Huawei")
LABELS = ("positive", "neutral", "negative")
EXPECTED_SEEDS = 240
EXPECTED_VARIANTS = 960
EXPECTED_MANUAL = 381
EXPECTED_AUTO = 579

COLUMNS = [
    "id", "created_at", "source", "brand", "text", "sentiment", "group_id",
    "scenario_type", "variant_index", "generation_model", "original_sentiment",
    "review_status", "review_method", "text_was_corrected", "label_was_corrected",
    "review_comment", "split",
]


def fail(message):
    raise ValueError(message)


def load_csv(path, required):
    if not path.is_file():
        fail(f"Не найден входной файл: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = set(required) - fields
        if missing:
            fail(f"В файле {path} отсутствуют столбцы: {sorted(missing)}")
        rows = list(reader)
    return rows


def norm(text):
    """Консервативная нормализация для точных повторов, без удаления знаков."""
    return " ".join(text.casefold().split())


def norm_loose(text):
    """Дополнительно игнорирует пунктуацию и пробелы (только сигнал)."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def explicit_brand(text, brand):
    return re.search(r"(?<!\w)" + re.escape(brand) + r"(?!\w)", text, re.I) is not None


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Атомарно заменяем каждый выходной файл только после полной валидации.
    fd, temporary = tempfile.mkstemp(prefix=".finalize_", suffix=".csv", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".finalize_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def make_splits(group_metadata):
    """Стратификация по исходным меткам сценариев; 20 групп на страту."""
    buckets = defaultdict(list)
    for group, (brand, base_label) in group_metadata.items():
        buckets[(brand, base_label)].append(group)
    rng = random.Random(SEED)
    assignment = {}
    for brand in BRANDS:
        for label in LABELS:
            ids = sorted(buckets[(brand, label)])
            if len(ids) != 20:
                fail(f"Для {brand}/{label} ожидается 20 сценариев, найдено {len(ids)}")
            rng.shuffle(ids)
            for n, group in enumerate(ids):
                assignment[group] = "train" if n < 14 else "val" if n < 17 else "test"
    return assignment


def main():
    draft = load_csv(
        DRAFT, {"id", "created_at", "source", "brand", "text", "sentiment", "group_id",
                "scenario_type", "variant_index", "review_status", "generation_model"}
    )
    queue = load_csv(
        QUEUE, {"id", "group_id", "brand", "sentiment", "generated_text", "original_text",
                "decision", "corrected_text", "corrected_sentiment", "review_comment"}
    )
    if len(draft) != 1200 or len(queue) != EXPECTED_VARIANTS:
        fail(f"Ожидали 1200 в черновике и 960 в очереди; получили {len(draft)} и {len(queue)}")

    draft_by_id = {}
    groups = defaultdict(list)
    for r in draft:
        ident = r["id"]
        if not ident or ident in draft_by_id:
            fail(f"Пустой/повторяющийся ID в черновике: {ident!r}")
        if r["brand"] not in BRANDS or r["sentiment"] not in LABELS:
            fail(f"Неизвестный бренд/метка: {ident}")
        if not r["text"].strip() or not r["source"].strip():
            fail(f"Пустой текст или источник: {ident}")
        try:
            datetime.fromisoformat(r["created_at"])
        except ValueError:
            fail(f"Неправильная дата в {ident}: {r['created_at']}")
        try:
            v = int(r["variant_index"])
        except ValueError:
            fail(f"Неверный variant_index: {ident}")
        if v not in range(5) or not re.fullmatch(r"scenario_\d{3}", r["group_id"]):
            fail(f"Неверный вариант/группа: {ident}")
        if r["id"] != f"S{r['group_id'].split('_')[1]}_V{v}":
            fail(f"ID не согласован с group_id и вариантом: {ident}")
        if v == 0 and r["review_status"] != "approved":
            fail(f"Не одобрен исходный сценарий: {ident}")
        draft_by_id[ident] = r
        groups[r["group_id"]].append(r)

    if len(groups) != EXPECTED_SEEDS or any(len(g) != 5 for g in groups.values()):
        fail("Ожидали 240 групп по 5 сообщений в каждой")
    group_meta = {}
    for gid, records in groups.items():
        indexes = {int(r["variant_index"]) for r in records}
        brands = {r["brand"] for r in records}
        original_labels = {r["sentiment"] for r in records}
        if indexes != set(range(5)) or len(brands) != 1 or len(original_labels) != 1:
            fail(f"Нарушена структура исходной группы: {gid}")
        base = next(r for r in records if r["variant_index"] == "0")
        group_meta[gid] = (base["brand"], base["sentiment"])

    by_id = {}
    decisions = Counter()
    for r in queue:
        ident = r["id"]
        if ident in by_id:
            fail(f"Дублирующийся ID в очереди: {ident}")
        source = draft_by_id.get(ident)
        if source is None or source["variant_index"] == "0":
            fail(f"Неизвестный вариант в очереди: {ident}")
        for key in ("group_id", "brand", "sentiment"):
            if r[key] != source[key]:
                fail(f"Изменён столбец {key} для {ident}")
        if r["generated_text"] != source["text"]:
            fail(f"Текст черновика не совпадает с очередью для {ident}")
        original = next(x for x in groups[source["group_id"]] if x["variant_index"] == "0")
        if r["original_text"] != original["text"]:
            fail(f"Оригинал не совпадает с очередью для {ident}")
        decision = r["decision"].strip()
        if decision not in {"", "approved"}:
            fail(f"Осталось нерешённое замечание ({ident}): {decision!r}")
        if not decision and any(r[x].strip() for x in ("corrected_text", "corrected_sentiment", "review_comment")):
            fail(f"Непроверенный вариант содержит решение/исправление: {ident}")
        corrected_label = r["corrected_sentiment"].strip()
        if corrected_label and corrected_label not in LABELS:
            fail(f"Некорректная новая метка для {ident}: {corrected_label!r}")
        if decision == "approved" and r["corrected_text"] and not r["corrected_text"].strip():
            fail(f"Пустое исправление для {ident}")
        by_id[ident] = r
        decisions[decision or "auto"] += 1

    if set(by_id) != {r["id"] for r in draft if r["variant_index"] != "0"}:
        fail("Очередь не покрывает ровно 960 вариантов")
    if decisions["approved"] != EXPECTED_MANUAL or decisions["auto"] != EXPECTED_AUTO:
        fail(f"Ожидали {EXPECTED_MANUAL} ручных и {EXPECTED_AUTO} автоматических решений; "
             f"получено: {dict(decisions)}. Возможно, выбран устаревший CSV.")

    split_for_group = make_splits(group_meta)
    final = []
    for original in draft:
        r = dict(original)
        q = by_id.get(r["id"])
        reviewed = q is None or q["decision"] == "approved"
        new_text = q["corrected_text"].strip() if q and q["corrected_text"].strip() else r["text"]
        new_label = q["corrected_sentiment"].strip() if q and q["corrected_sentiment"].strip() else r["sentiment"]
        r["original_sentiment"] = r["sentiment"]
        r["text"] = new_text
        r["sentiment"] = new_label
        r["review_status"] = "approved" if reviewed else "auto_accepted_unreviewed"
        r["review_method"] = (
            "human_reviewed_seed" if q is None else
            "human_reviewed_variant" if reviewed else
            "automatic_screening_only"
        )
        r["text_was_corrected"] = "1" if new_text != original["text"] else "0"
        r["label_was_corrected"] = "1" if new_label != original["sentiment"] else "0"
        r["review_comment"] = q["review_comment"] if q and reviewed else ""
        r["split"] = split_for_group[r["group_id"]]
        final.append(r)

    strict_seen = {}
    loose_seen = {}
    near_duplicates = []
    cross_split_duplicates = []
    missing_brand = []
    for r in final:
        ident = r["id"]
        s = norm(r["text"])
        if not s:
            fail(f"Пустой финальный текст: {ident}")
        if s in strict_seen:
            fail(f"Точный текстовый повтор: {strict_seen[s]} и {ident}")
        strict_seen[s] = ident
        n = norm_loose(r["text"])
        if n in loose_seen:
            prev = loose_seen[n]
            pair = {"id_1": prev["id"], "id_2": ident, "group_1": prev["group_id"],
                    "group_2": r["group_id"]}
            near_duplicates.append(pair)
            if prev["group_id"] != r["group_id"]:
                cross_split_duplicates.append(pair)
        else:
            loose_seen[n] = r
        if not explicit_brand(r["text"], r["brand"]):
            missing_brand.append({"id": ident, "brand": r["brand"], "text": r["text"]})
    if cross_split_duplicates:
        fail(f"Повторы текста между разными группами: {cross_split_duplicates[:8]}")

    split_groups = {k: {r["group_id"] for r in final if r["split"] == k}
                    for k in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_groups[a] & split_groups[b]:
            fail(f"Утечка групп между {a} и {b}")
    subsets = {k: [r for r in final if r["split"] == k] for k in ("train", "val", "test")}
    if [len(subsets[x]) for x in ("train", "val", "test")] != [840, 180, 180]:
        fail("Нарушено разбиение 840/180/180")

    by_review = Counter(r["review_method"] for r in final)
    by_sentiment = Counter(r["sentiment"] for r in final)
    by_brand = Counter(r["brand"] for r in final)
    cross = Counter((r["brand"], r["sentiment"]) for r in final)
    lengths = [len(r["text"]) for r in final]
    passport = {
        "dataset_name": "Synthetic Russian-language brand sentiment posts (v1)",
        "purpose": "Классификация тональности сообщений о брендах Apple, Samsung, Xiaomi, Huawei",
        "synthetic_data": True,
        "data_generation": "240 вручную одобренных сценариев; 4 варианта на сценарий, сгенерированные gemma3:4b",
        "random_seed": SEED,
        "total_rows": len(final),
        "unique_groups": len(groups),
        "brands": dict(by_brand),
        "sentiment_distribution": dict(by_sentiment),
        "brand_sentiment_distribution": {brand: {label: cross[(brand, label)] for label in LABELS} for brand in BRANDS},
        "missing_values": {col: sum(not str(r[col]).strip() for r in final) for col in ("id", "created_at", "source", "brand", "text", "sentiment", "group_id")},
        "exact_duplicates": 0,
        "punctuation_insensitive_duplicate_pairs": near_duplicates,
        "rows_without_literal_brand_mention": missing_brand,
        "reviews": dict(by_review),
        "corrected_texts": sum(r["text_was_corrected"] == "1" for r in final),
        "corrected_labels": sum(r["label_was_corrected"] == "1" for r in final),
        "average_text_length_chars": round(sum(lengths) / len(lengths), 1),
        "min_text_length_chars": min(lengths),
        "max_text_length_chars": max(lengths),
        "splitting": {
            "method": "Групповая детерминированная стратификация по бренду и ИСХОДНОЙ метке сценария",
            "group_key": "group_id",
            "seed": SEED,
            "reason": "Все 5 вариантов одного сценария в одной выборке, без утечки между train/val/test",
            "target_ratio": "70/15/15",
            "splits": {name: {"rows": len(rows), "groups": len(split_groups[name]),
                              "labels": dict(Counter(r["sentiment"] for r in rows))}
                       for name, rows in subsets.items()},
            "test_data_policy": "Использовать test только для финальной оценки, не для подбора модели или промптов"
        },
        "limitations": [
            "Данные синтетические: не являются репрезентативной случайной выборкой реальных соцсетей.",
            f"{EXPECTED_AUTO} сгенерированных вариантов не проходили ручную проверку; маркированы как auto_accepted_unreviewed.",
            "Автоматический скрининг не гарантирует правильность тональности и фактов.",
            "Метаданные о времени и источнике синтетические и не должны трактоваться как реальные публикации.",
            "Некоторые варианты одного сценария имеют разные итоговые метки после ручной корректировки.",
            "Сходство по смыслу между разными группами не исключено и требует отдельного анализа."
        ],
        "inputs": {"draft_csv": str(DRAFT), "manual_review_queue_csv": str(QUEUE)},
        "outputs": {
            "full": str(OUTPUT / "brand_sentiment_final.csv"),
            "train": str(OUTPUT / "train_final.csv"),
            "val": str(OUTPUT / "val_final.csv"),
            "test": str(OUTPUT / "test_final.csv"),
        },
    }

    write_csv(OUTPUT / "brand_sentiment_final.csv", final)
    for name, rows in subsets.items():
        write_csv(OUTPUT / f"{name}_final.csv", rows)
    write_json(DOCS / "dataset_passport_final.json", passport)

    print("\n=== ИТОГОВЫЙ ДАТАСЕТ СОБРАН ===")
    print(f"Записей: {len(final)}; групп: {len(groups)}")
    print("Прошли ручную проверку:", by_review["human_reviewed_seed"] + by_review["human_reviewed_variant"])
    print("Приняты только после автоматического скрининга:", by_review["automatic_screening_only"])
    print("Исправлений текста:", passport["corrected_texts"], "| изменений метки:", passport["corrected_labels"])
    print("Баланс меток:", dict(by_sentiment))
    print("Train / Val / Test:", "/".join(str(len(subsets[x])) for x in ("train", "val", "test")))
    print("Сходные тексты только с различием в пунктуации:", len(near_duplicates))
    for pair in near_duplicates[:5]:
        print(f"  ВНИМАНИЕ: {pair['id_1']} и {pair['id_2']} (группы {pair['group_1']}, {pair['group_2']})")
    print("Без буквального названия бренда:", len(missing_brand),
          "(возможны названия продуктов вместо бренда)")
    print("Файлы: data/processed/*_final.csv и docs/dataset_passport_final.json")
    print("ВАЖНО: 579 вариантов не проходили ручную проверку; статус отражён в CSV и паспорте.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print("ОШИБКА:", error)
        raise SystemExit(1)
