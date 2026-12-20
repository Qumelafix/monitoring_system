import csv
import os
from collections import Counter
from pathlib import Path

CATALOG = Path("data/raw/scenario_catalog.csv")
BATCH_SIZE = 12

def save_catalog(rows, columns):
    """Безопасно сохраняет результаты проверки."""
    temp_path = CATALOG.with_suffix(".tmp")

    with temp_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp_path, CATALOG)


def main():
    if not CATALOG.exists():
        raise FileNotFoundError(
            f"Каталог не найден: {CATALOG}"
        )

    with CATALOG.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        rows = list(reader)

    pending = [
        row for row in rows
        if row["review_status"] == "pending"
    ]

    if not pending:
        print("Все сценарии уже рассмотрены.")
        return

    batch = pending[:BATCH_SIZE]

    print("\n=== ПРОВЕРКА СЦЕНАРИЕВ ===")
    print(f"Всего: {len(rows)}")
    print(f"Ожидают проверки: {len(pending)}")
    print(f"В текущей партии: {len(batch)}")

    print("\nКоманды:")
    print("a — одобрить")
    print("r — отправить на доработку")
    print("s — пропустить")
    print("q — закончить проверку")

    for index, row in enumerate(batch, start=1):
        print("\n" + "=" * 60)
        print(f"Сценарий {index}/{len(batch)}")
        print(f"ID: {row['scenario_id']}")
        print(f"Бренд: {row['brand']}")
        print(f"Тональность: {row['sentiment']}")
        print(f"Тип: {row['scenario_type']}")
        print(f"\nТЕКСТ:\n{row['base_text']}")
        print("=" * 60)

        while True:
            choice = input(
                "\nРешение (a/r/s/q): "
            ).strip().lower()

            if choice in {"a", "r", "s", "q"}:
                break

            print("Введите a, r, s или q.")

        if choice == "q":
            break

        if choice == "s":
            continue

        if choice == "a":
            row["review_status"] = "approved"
            row["review_comment"] = ""
            print("Сценарий одобрен.")

        if choice == "r":
            reason = input(
                "Укажите причину доработки: "
            ).strip()

            if not reason:
                print(
                    "Причина не указана. "
                    "Сценарий остаётся pending."
                )
                continue

            row["review_status"] = "needs_revision"
            row["review_comment"] = reason
            print("Сценарий отправлен на доработку.")

        # Сохраняем решение сразу после проверки.
        save_catalog(rows, columns)

    counts = Counter(
        row["review_status"] for row in rows
    )

    print("\n=== РЕЗУЛЬТАТ ПРОВЕРКИ ===")
    print(f"Одобрено: {counts['approved']}")
    print(f"На доработку: {counts['needs_revision']}")
    print(f"Ожидают проверки: {counts['pending']}")
    print(f"Каталог сохранён: {CATALOG}")


if __name__ == "__main__":
    main()
