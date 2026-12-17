import csv
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

RANDOM_SEED = 42

BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = ["positive", "neutral", "negative"]
SOURCES = ["Telegram", "VK", "X", "Pikabu"]

# Вручную подготовленные базовые сценарии.
# Формат: (бренд, тональность, текст).
# Каждый сценарий в дальнейшем можно расширять
# самостоятельными перефразированиями.

SEEDS = [
    # APPLE — POSITIVE
    ("Apple", "positive",
     "Ночные фотографии на Apple iPhone приятно удивили. Даже без вспышки всё чётко 📸"),
    ("Apple", "positive",
     "Часам Apple уже три года, а работают без единого сбоя. Отличная покупка!"),
    ("Apple", "positive",
     "Да, техника Apple дорогая, но за удобство и стабильность я готов платить."),

    # APPLE — NEUTRAL
    ("Apple", "neutral",
     "Apple добавила в каталог несколько новых цветов чехлов."),
    ("Apple", "neutral",
     "Подскажите, когда состоится следующая презентация Apple?"),
    ("Apple", "neutral",
     "В продаже появился Apple iPhone с накопителем на 256 ГБ."),

    # APPLE — NEGATIVE
    ("Apple", "negative",
     "После обновления Apple iPhone разряжается к обеду. Очень раздражает."),
    ("Apple", "negative",
     "Спасибо Apple за очередное обновление, после которого половина приложений вылетает 🙃"),
    ("Apple", "negative",
     "Камера Apple отличная, но батарея настолько слабая, что телефон не могу рекомендовать."),

    # SAMSUNG — POSITIVE
    ("Samsung", "positive",
     "У Samsung потрясающий экран. После старого телефона разница огромная."),
    ("Samsung", "positive",
     "Samsung наконец сделал смартфон, который спокойно держит заряд два дня. Кайф!"),
    ("Samsung", "positive",
     "Наушники Samsung оказались удобнее, чем я ожидала. Звук тоже отличный."),

    # SAMSUNG — NEUTRAL
    ("Samsung", "neutral",
     "Samsung представила новую серию смартфонов на сегодняшней презентации."),
    ("Samsung", "neutral",
     "Кто-нибудь знает, когда Samsung начнёт продавать эту модель в Беларуси?"),
    ("Samsung", "neutral",
     "В характеристиках Samsung указана поддержка беспроводной зарядки."),

    # SAMSUNG — NEGATIVE
    ("Samsung", "negative",
     "Будильник Samsung не сработал после обновления. Из-за этого опоздал на работу."),
    ("Samsung", "negative",
     "Фото на Samsung при хорошем освещении нормальные, но ночью сплошное мыло."),
    ("Samsung", "negative",
     "Телефон Samsung уже третий раз зависает во время звонка. Надоело."),

    # XIAOMI — POSITIVE
    ("Xiaomi", "positive",
     "За свои деньги Xiaomi просто находка. Работает быстро, всё устраивает."),
    ("Xiaomi", "positive",
     "У Xiaomi зарядка настолько быстрая, что теперь сложно вернуться к старому телефону."),
    ("Xiaomi", "positive",
     "Робот-пылесос Xiaomi реально облегчил уборку. Пользуюсь каждый день 😊"),

    # XIAOMI — NEUTRAL
    ("Xiaomi", "neutral",
     "Для Xiaomi вышла новая версия прошивки. Размер обновления — около 2 ГБ."),
    ("Xiaomi", "neutral",
     "В магазине появились две новые модели смартфонов Xiaomi."),
    ("Xiaomi", "neutral",
     "Ищу отзывы владельцев Xiaomi: как ведёт себя телефон спустя год?"),

    # XIAOMI — NEGATIVE
    ("Xiaomi", "negative",
     "На Xiaomi постоянно выскакивает реклама в системных приложениях. Бесит."),
    ("Xiaomi", "negative",
     "Xiaomi теряет Bluetooth-соединение с наушниками по несколько раз за день."),
    ("Xiaomi", "negative",
     "Приложение камеры на Xiaomi вылетает почти при каждом запуске. Разочарование."),

    # HUAWEI — POSITIVE
    ("Huawei", "positive",
     "Часы Huawei приятно удивили автономностью: заряжаю раз в неделю."),
    ("Huawei", "positive",
     "Купила наушники Huawei и не пожалела. Шумоподавление работает отлично."),
    ("Huawei", "positive",
     "Роутер Huawei стабильно работает уже год. Ни одного обрыва связи."),

    # HUAWEI — NEUTRAL
    ("Huawei", "neutral",
     "Huawei анонсировала новую линейку носимых устройств."),
    ("Huawei", "neutral",
     "В описании Huawei указана поддержка нескольких спутниковых систем."),
    ("Huawei", "neutral",
     "Кто знает, появится ли эта модель Huawei в местных магазинах?"),

    # HUAWEI — NEGATIVE
    ("Huawei", "negative",
     "Часы Huawei перестали синхронизировать тренировки с приложением. Очень неудобно."),
    ("Huawei", "negative",
     "Мой Huawei сильно нагревается даже при обычном просмотре видео."),
    ("Huawei", "negative",
     "Ну спасибо Huawei: после обновления уведомления приходят с задержкой в час."),
]


def generate_pilot():
    rng = random.Random(RANDOM_SEED)

    # Контроль количества и разметки исходных примеров
    assert len(SEEDS) == 36
    assert len(set(text.casefold() for _, _, text in SEEDS)) == len(SEEDS)

    distribution = Counter(
        (brand, sentiment)
        for brand, sentiment, _ in SEEDS
    )

    for brand in BRANDS:
        for sentiment in LABELS:
            assert distribution[(brand, sentiment)] == 3

    rows = []
    start_date = datetime(2026, 9, 1)

    for index, (brand, sentiment, text) in enumerate(SEEDS, start=1):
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
        })

    output_path = Path(
        "data/raw/synthetic_brand_reviews_pilot.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "id", "created_at", "source", "brand",
                "text", "sentiment", "group_id"
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Создан файл: {output_path}")
    print(f"Всего сообщений: {len(rows)}")
    print("Распределение по брендам и тональности:")

    for brand in BRANDS:
        counts = [
            distribution[(brand, sentiment)]
            for sentiment in LABELS
        ]
        print(f"{brand}: {dict(zip(LABELS, counts))}")

    print("Проверка завершена успешно.")


if __name__ == "__main__":
    generate_pilot()
