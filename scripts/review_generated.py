#!/usr/bin/env python3
"""Интерактивная ручная проверка черновика датасета.

Запускать из корня monitoring_system:
    python3 scripts/review_generated.py --priority high --limit 20
    python3 scripts/review_generated.py --summary

Редактирует только dataset_review_queue.csv, не исходный датасет.
Каждое решение сохраняется атомарно сразу после ввода.
"""
import argparse
import csv
import os
import re
from collections import Counter
from pathlib import Path

QUEUE = Path("data/processed/dataset_review_queue.csv")
DRAFT = Path("data/raw/synthetic_brand_reviews_draft_v2.csv")
REQUIRED_QUEUE = {
    "id", "group_id", "brand", "sentiment", "original_text",
    "generated_text", "warnings", "priority", "decision",
    "corrected_text", "corrected_sentiment", "review_comment",
}
ALLOWED_DECISIONS = {"", "approved", "needs_revision"}


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл: {path}")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"Нет заголовка CSV: {path}")
        return reader.fieldnames, list(reader)


def save_atomic(rows, columns):
    tmp = QUEUE.with_name(QUEUE.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, QUEUE)


def has_brand(text, brand):
    return re.search(r"(?<!\w)" + re.escape(brand) + r"(?!\w)", text, re.I) is not None


def normalize(text):
    return " ".join(text.casefold().split())


def check_integrity(columns, rows, draft_rows):
    absent = REQUIRED_QUEUE - set(columns)
    if absent:
        raise ValueError(f"В очереди отсутствуют поля: {sorted(absent)}")
    if len(rows) != 960:
        raise ValueError(f"Ожидалось 960 записей очереди, найдено {len(rows)}")
    all_draft = {r["id"]: r for r in draft_rows}
    if len(all_draft) != 1200:
        raise ValueError("Исходный черновик должен содержать 1200 уникальных ID.")
    ids = set()
    for row in rows:
        ident = row["id"]
        if ident in ids:
            raise ValueError(f"Повторный ID в очереди: {ident}")
        ids.add(ident)
        source = all_draft.get(ident)
        if source is None or source["variant_index"] == "0":
            raise ValueError(f"Нет соответствующего варианта в черновике: {ident}")
        for field in ("brand", "sentiment", "group_id"):
            if row[field] != source[field]:
                raise ValueError(f"Изменились сведения '{field}' для {ident}.")
        if row["generated_text"] != source["text"]:
            raise ValueError(f"Исходный текст изменился для {ident}.")
        if row["decision"] not in ALLOWED_DECISIONS:
            raise ValueError(f"Неизвестный статус для {ident}: {row['decision']}")
    return True


def stats(rows):
    counts = Counter(r["decision"] or "pending" for r in rows)
    print("\n=== ПРОГРЕСС РУЧНОЙ ПРОВЕРКИ ===")
    print("Всего вариантов:", len(rows))
    print("Одобрено:", counts["approved"])
    print("На доработку:", counts["needs_revision"])
    print("Ещё без решения:", counts["pending"])
    for priority in ("high", "normal"):
        pending = sum(r["priority"] == priority and not r["decision"] for r in rows)
        print(f"Ожидают проверки ({priority}): {pending}")
    print("Одобрено с исправлением текста:", sum(
        r["decision"] == "approved" and bool(r["corrected_text"].strip()) for r in rows
    ))


def ask(prompt):
    try:
        return input(prompt).strip()
    except (KeyboardInterrupt, EOFError):
        print("\nПроверка прервана. Все ранее принятые решения сохранены.")
        return "q"


def review(rows, columns, selected):
    print("\nКоманды: a — одобрить; e — исправить текст и одобрить;")
    print("         r — на доработку; s — пропустить; q — выйти.\n")
    for pos, row in enumerate(selected, start=1):
        print("\n" + "=" * 65)
        print(f"{pos}/{len(selected)} | {row['id']} | {row['brand']} | {row['sentiment']}")
        print(f"Тип: {row.get('scenario_type','')} | Приоритет: {row['priority']}")
        print(f"Замечания аудита: {row['warnings'] or 'нет'}")
        if row["decision"] == "needs_revision":
            print(f"Ранее отправлено на доработку: {row['review_comment']}")
        print(f"\nОРИГИНАЛ:\n{row['original_text']}")
        print(f"\nВАРИАНТ:\n{row['generated_text']}")
        print("=" * 65)
        while True:
            choice = ask("Решение (a/e/r/s/q): ").lower()
            if choice in {"a", "e", "r", "s", "q"}:
                break
            print("Введите a, e, r, s или q.")
        if choice == "q":
            break
        if choice == "s":
            continue

        if choice == "a":
            confirm = ask("Подтверждаете смысл и метку? (y/n): ").lower()
            if confirm != "y":
                print("Не одобрено, остаётся без решения.")
                continue
            row["decision"] = "approved"
            row["corrected_text"] = ""
            row["corrected_sentiment"] = ""
            row["review_comment"] = ""

        if choice == "e":
            print("Нужно сохранить исходный смысл и указанную метку тональности.")
            new_text = ask("Введите полностью исправленный текст: ")
            if new_text == "q":
                break
            if len(new_text) < 10:
                print("Текст слишком короткий; решение не сохранено.")
                continue
            if not has_brand(new_text, row["brand"]):
                print("Исправление должно явно содержать целевой бренд; решение не сохранено.")
                continue
            if "**" in new_text or "```" in new_text:
                print("Удалите Markdown-разметку; решение не сохранено.")
                continue
            others = {
                normalize((r["corrected_text"] or r["generated_text"]))
                for r in rows if r["id"] != row["id"]
            }
            if normalize(new_text) in others:
                print("Такой текст уже есть в очереди; решение не сохранено.")
                continue
            note = ask("Краткая причина правки: ")
            if note == "q":
                break
            if not note:
                print("Укажите причину; решение не сохранено.")
                continue
            confirm = ask("Подтверждаете смысл и исходную метку после правки? (y/n): ").lower()
            if confirm != "y":
                print("Правка не сохранена, запись остаётся в прежнем состоянии.")
                continue
            row["decision"] = "approved"
            row["corrected_text"] = new_text
            row["corrected_sentiment"] = ""
            row["review_comment"] = note

        if choice == "r":
            note = ask("Почему нужна доработка: ")
            if note == "q":
                break
            if not note:
                print("Нужна причина; решение не сохранено.")
                continue
            row["decision"] = "needs_revision"
            row["corrected_text"] = ""
            row["corrected_sentiment"] = ""
            row["review_comment"] = note

        save_atomic(rows, columns)
        print(f"Сохранено: {row['id']} — {row['decision']}")
    stats(rows)


def main():
    parser = argparse.ArgumentParser(description="Смысловая проверка новых вариантов.")
    parser.add_argument("--priority", choices=["high", "normal", "all"], default="high")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--revisit", action="store_true",
                        help="Повторно проверить записи needs_revision вместо pending")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit должен быть положительным числом")

    columns, rows = read_csv(QUEUE)
    _, draft_rows = read_csv(DRAFT)
    check_integrity(columns, rows, draft_rows)
    if args.summary:
        stats(rows)
        return
    selected = [
        r for r in rows
        if (r["decision"] == "needs_revision" if args.revisit else not r["decision"]) and
        (args.priority == "all" or r["priority"] == args.priority)
    ][:args.limit]
    if not selected:
        print("Нет непроверенных записей для выбранного приоритета.")
        stats(rows)
        return
    print(f"Начинаем проверку: {len(selected)} записей.")
    review(rows, columns, selected)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        print("ОШИБКА:", error)
        raise SystemExit(1)
