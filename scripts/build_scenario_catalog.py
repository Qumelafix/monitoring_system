import csv
from collections import Counter
from pathlib import Path

INPUT_PATH = Path(
    "data/raw/synthetic_brand_reviews_extended.csv"
)

OUTPUT_PATH = Path(
    "data/raw/scenario_catalog.csv"
)

BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = ["positive", "neutral", "negative"]

COLUMNS = [
    "scenario_id",
    "brand",
    "sentiment",
    "scenario_type",
    "base_text",
    "review_status",
    "review_comment",
]


def build_catalog():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Не найден исходный файл: {INPUT_PATH}"
        )

    # Не перезаписываем каталог, если инженер
    # данных уже начал вручную проверять записи.
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Каталог уже существует: {OUTPUT_PATH}"
        )

    with INPUT_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        source_rows = list(csv.DictReader(file))

    catalog = []
    scenario_ids = set()
    normalized_texts = set()
    distribution = Counter()

    for row in source_rows:
        scenario_id = row["group_id"].strip()
        brand = row["brand"].strip()
        sentiment = row["sentiment"].strip()
        text = row["text"].strip()
        scenario_type = row["scenario_type"].strip()

        if scenario_id in scenario_ids:
            raise ValueError(
                f"Повторный сценарий: {scenario_id}"
            )

        if brand not in BRANDS:
            raise ValueError(f"Неизвестный бренд: {brand}")

        if sentiment not in LABELS:
            raise ValueError(
                f"Неизвестная тональность: {sentiment}"
            )

        normalized = " ".join(text.casefold().split())

        if not normalized or normalized in normalized_texts:
            raise ValueError(
                "Пустой или повторяющийся текст"
            )

        scenario_ids.add(scenario_id)
        normalized_texts.add(normalized)
        distribution[(brand, sentiment)] += 1

        catalog.append({
            "scenario_id": scenario_id,
            "brand": brand,
            "sentiment": sentiment,
            "scenario_type": scenario_type,
            "base_text": text,
            "review_status": "pending",
            "review_comment": "",
        })

    if len(catalog) != 72:
        raise ValueError(
            f"Ожидалось 72 сценария, получено {len(catalog)}"
        )

    for brand in BRANDS:
        for sentiment in LABELS:
            if distribution[(brand, sentiment)] != 6:
                raise ValueError(
                    f"Неверное количество: {brand}/{sentiment}"
                )

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=COLUMNS
        )
        writer.writeheader()
        writer.writerows(catalog)

    print("Каталог сценариев успешно создан!")
    print(f"Файл: {OUTPUT_PATH}")
    print(f"Количество сценариев: {len(catalog)}")
    print(f"Уникальных ID: {len(scenario_ids)}")
    print(f"Требуют проверки: {len(catalog)}")

    print("\nРаспределение:")
    for brand in BRANDS:
        print(
            brand,
            {
                label: distribution[(brand, label)]
                for label in LABELS
            }
        )


if __name__ == "__main__":
    build_catalog()
