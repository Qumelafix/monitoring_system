import csv
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

INPUT_PATH = Path("data/raw/synthetic_brand_reviews_pilot.csv")
OUTPUT_PATH = Path("data/raw/synthetic_brand_reviews_extended.csv")

BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = ["positive", "neutral", "negative"]
SOURCES = ["Telegram", "VK", "X", "Pikabu"]

# Новые независимые сценарии.
# Формат: бренд, метка, тип сценария, текст.

NEW_SCENARIOS = [
    # APPLE — POSITIVE
    ("Apple", "positive", "comparison",
     "У подруги Samsung экран ярче, но мой Apple iPhone снимает видео заметно лучше. Очень довольна."),
    ("Apple", "positive", "qualified_positive",
     "Да, у Apple аксессуары недешёвые, зато мой MacBook уже четвёртый год работает как новый."),
    ("Apple", "positive", "personal_experience",
     "Apple реально выручила: все заметки перенеслись на новый телефон без лишней возни."),

    # APPLE — NEUTRAL
    ("Apple", "neutral", "question",
     "Кто знает, сколько стоит замена аккумулятора в сервисе Apple?"),
    ("Apple", "neutral", "factual",
     "В каталоге Apple Watch есть версии с GPS и с поддержкой сотовой связи."),
    ("Apple", "neutral", "question",
     "Подскажите, какой кабель нужен для подключения монитора к Apple MacBook?"),

    # APPLE — NEGATIVE
    ("Apple", "negative", "sarcasm",
     "Ну конечно, Apple, очень удобно — новый кабель перестал заряжать телефон прямо перед поездкой 🙄"),
    ("Apple", "negative", "qualified_negative",
     "У Apple отличная камера, но iPhone снова перегревается при видеозвонках. Уже устала."),
    ("Apple", "negative", "personal_experience",
     "AirDrop на моём Apple срабатывает через раз. Постоянно приходится пересылать файлы вручную."),

    # SAMSUNG — POSITIVE
    ("Samsung", "positive", "comparison",
     "Перешла с Xiaomi на Samsung: интерфейс понятнее, ничего не тормозит. Рада, что сменила."),
    ("Samsung", "positive", "qualified_positive",
     "Samsung тяжеловат, зато экран настолько хорош, что фильмы смотреть одно удовольствие."),
    ("Samsung", "positive", "personal_experience",
     "Samsung, спасибо за удобные настройки доступности: мама сама разобралась с телефоном."),

    # SAMSUNG — NEUTRAL
    ("Samsung", "neutral", "discussion",
     "В чате обсуждают, какой объём памяти выбрать у Samsung: 128 или 256 ГБ."),
    ("Samsung", "neutral", "question",
     "Когда Samsung планирует обновить линейку планшетов?"),
    ("Samsung", "neutral", "factual",
     "На коробке телефона Samsung указан серийный номер и страна производства."),

    # SAMSUNG — NEGATIVE
    ("Samsung", "negative", "sarcasm",
     "Samsung, классное обновление: теперь клавиатура пропадает при каждом втором сообщении 🙃"),
    ("Samsung", "negative", "qualified_negative",
     "В Samsung хорошая камера, но микрофон постоянно хрипит во время звонков. Придётся сдавать."),
    ("Samsung", "negative", "comparison",
     "После перехода с Apple на Samsung стала чаще пропадать сеть. Уже жалею о покупке."),

    # XIAOMI — POSITIVE
    ("Xiaomi", "positive", "personal_experience",
     "Две недели тестирую Xiaomi: ничего не зависает, GPS ловит быстро. Приятно удивлён."),
    ("Xiaomi", "positive", "qualified_positive",
     "Камера Xiaomi не флагманская, зато батарея живёт два дня. Для меня это важнее."),
    ("Xiaomi", "positive", "personal_experience",
     "Маме взяли недорогой Xiaomi, теперь сама отправляет видео и очень довольна покупкой."),

    # XIAOMI — NEUTRAL
    ("Xiaomi", "neutral", "discussion",
     "На форуме обсуждают, какие модели Xiaomi получат следующую версию оболочки."),
    ("Xiaomi", "neutral", "question",
     "В комплекте с новым Xiaomi идёт зарядный блок или его нужно докупать?"),
    ("Xiaomi", "neutral", "factual",
     "В описании смартфона Xiaomi указаны два слота для SIM-карт."),

    # XIAOMI — NEGATIVE
    ("Xiaomi", "negative", "sarcasm",
     "Xiaomi, спасибо за квест: чтобы отключить рекламу, пришлось копаться в настройках полвечера 🙃"),
    ("Xiaomi", "negative", "qualified_negative",
     "Экран Xiaomi яркий, спору нет, но телефон уже два раза сам перезагрузился. Больше не доверяю."),
    ("Xiaomi", "negative", "comparison",
     "Старый Samsung держал связь лучше: мой Xiaomi в метро постоянно теряет сеть. Разочарован."),

    # HUAWEI — POSITIVE
    ("Huawei", "positive", "personal_experience",
     "Наушники Huawei не выпадают даже на пробежке. Наконец-то нашла удобную модель."),
    ("Huawei", "positive", "qualified_positive",
     "У Huawei не всё идеально с приложениями, зато планшет для учёбы оказался очень удобным."),
    ("Huawei", "positive", "comparison",
     "Перешёл с Xiaomi на Huawei ради часов: заряд держат заметно дольше. Покупкой доволен."),

    # HUAWEI — NEUTRAL
    ("Huawei", "neutral", "factual",
     "Huawei опубликовала описание новой модели часов с перечнем датчиков."),
    ("Huawei", "neutral", "question",
     "Подскажите, какие ремешки подходят к Huawei Watch?"),
    ("Huawei", "neutral", "factual",
     "На сайте Huawei появилась инструкция по переносу контактов на новое устройство."),

    # HUAWEI — NEGATIVE
    ("Huawei", "negative", "sarcasm",
     "Спасибо Huawei: уведомление приходит уже после того, как я прочитала сообщение 🙃"),
    ("Huawei", "negative", "qualified_negative",
     "У Huawei красивый корпус, но планшет зависает при открытии PDF. Пользоваться неудобно."),
    ("Huawei", "negative", "comparison",
     "На старых часах Samsung шаги считались точнее, Huawei иногда добавляет лишнюю тысячу."),
]


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Не найден исходный файл: {INPUT_PATH}")

    with INPUT_PATH.open(encoding="utf-8-sig", newline="") as file:
        existing = list(csv.DictReader(file))

    if len(existing) != 36:
        raise ValueError(
            f"Ожидалось 36 исходных записей, получено {len(existing)}"
        )

    if len(NEW_SCENARIOS) != 36:
        raise ValueError("Нужно ровно 36 новых сценариев.")

    rows = []

    for row in existing:
        row["scenario_type"] = "base"
        rows.append(row)

    rng = random.Random(4242)
    start_date = datetime(2026, 9, 1)

    for index, (brand, sentiment, kind, text) in enumerate(
        NEW_SCENARIOS, start=37
    ):
        created_at = start_date + timedelta(
            days=rng.randint(0, 60),
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
        )

        rows.append({
            "id": f"P{index:03d}",
            "created_at": created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "source": rng.choice(SOURCES),
            "brand": brand,
            "text": text,
            "sentiment": sentiment,
            "group_id": f"scenario_{index:03d}",
            "scenario_type": kind,
        })

    # Проверяем уникальность идентификаторов и текстов.
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Обнаружены повторные ID.")

    texts = {
        " ".join(row["text"].casefold().split())
        for row in rows
    }

    if len(texts) != len(rows):
        raise ValueError("Обнаружены повторяющиеся тексты.")

    distribution = Counter(
        (row["brand"], row["sentiment"])
        for row in rows
    )

    for brand in BRANDS:
        for label in LABELS:
            if distribution[(brand, label)] != 6:
                raise ValueError(
                    f"Неверное количество для {brand}/{label}"
                )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "id", "created_at", "source", "brand", "text",
        "sentiment", "group_id", "scenario_type"
    ]

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Создан файл: {OUTPUT_PATH}")
    print(f"Всего сообщений: {len(rows)}")
    print(f"Уникальных текстов: {len(texts)}")
    print(f"Уникальных сценариев: {len(set(row['group_id'] for row in rows))}")

    print("\nРаспределение:")
    for brand in BRANDS:
        counts = {
            label: distribution[(brand, label)]
            for label in LABELS
        }
        print(f"{brand}: {counts}")

    print("\nРасширение завершено успешно.")


if __name__ == "__main__":
    main()
