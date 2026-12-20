import csv
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REQUIRED_COLUMNS = {
    "id", "created_at", "source", "brand",
    "text", "sentiment", "group_id"
}

BRANDS = {"Apple", "Samsung", "Xiaomi", "Huawei"}
LABELS = {"positive", "neutral", "negative"}


def normalize(text):
    """Нормализация для поиска точных текстовых повторов."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def validate_dataset(file_path):
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        missing_columns = REQUIRED_COLUMNS - columns
        if missing_columns:
            raise ValueError(
                f"Отсутствуют столбцы: {sorted(missing_columns)}"
            )

        rows = list(reader)

    errors = []
    ids = set()
    seen_texts = {}
    groups = {}
    distribution = Counter()

    for line_number, row in enumerate(rows, start=2):
        record_id = (row["id"] or "").strip()
        brand = (row["brand"] or "").strip()
        sentiment = (row["sentiment"] or "").strip()
        text = (row["text"] or "").strip()
        source = (row["source"] or "").strip()
        group_id = (row["group_id"] or "").strip()
        created_at = (row["created_at"] or "").strip()

        if not record_id or record_id in ids:
            errors.append(f"Строка {line_number}: пустой/повторный ID")
        ids.add(record_id)

        if brand not in BRANDS:
            errors.append(f"Строка {line_number}: неверный бренд")

        if sentiment not in LABELS:
            errors.append(f"Строка {line_number}: неверная метка")

        if not text:
            errors.append(f"Строка {line_number}: пустой текст")

        if not source or not group_id:
            errors.append(
                f"Строка {line_number}: пустой source/group_id"
            )

        try:
            datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            errors.append(f"Строка {line_number}: неверная дата")

        if text:
            key = (brand, normalize(text))
            if key in seen_texts:
                errors.append(
                    f"Строка {line_number}: повтор текста "
                    f"(первая запись: {seen_texts[key]})"
                )
            else:
                seen_texts[key] = record_id

        if group_id:
            group_value = (brand, sentiment)
            if group_id in groups and groups[group_id] != group_value:
                errors.append(
                    f"Строка {line_number}: конфликт меток в group_id"
                )
            groups[group_id] = group_value

        distribution[(brand, sentiment)] += 1

    print("\n=== ПРОВЕРКА ДАТАСЕТА ===")
    print(f"Файл: {path}")
    print(f"Количество записей: {len(rows)}")
    print(f"Уникальных ID: {len(ids)}")
    print(f"Групп сценариев: {len(groups)}")

    print("\nРаспределение по брендам и тональности:")
    for brand in sorted(BRANDS):
        for label in sorted(LABELS):
            print(f"{brand:8} {label:8}: {distribution[(brand, label)]}")

    print(f"\nНайдено ошибок: {len(errors)}")

    for error in errors[:20]:
        print("ОШИБКА:", error)

    if len(errors) > 20:
        print(f"И ещё {len(errors) - 20} ошибок...")

    if errors:
        print("\nРезультат: проверка НЕ пройдена")
        return False

    print("\nРезультат: проверка пройдена успешно")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Использование: python3 scripts/validate_dataset.py путь.csv")
        sys.exit(1)

    try:
        valid = validate_dataset(sys.argv[1])
        sys.exit(0 if valid else 1)
    except (FileNotFoundError, ValueError) as error:
        print("Ошибка:", error)
        sys.exit(1)
