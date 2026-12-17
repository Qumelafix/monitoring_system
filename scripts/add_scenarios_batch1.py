import csv
import os
from collections import Counter
from pathlib import Path

CATALOG = Path("data/raw/scenario_catalog.csv")

BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = ["positive", "neutral", "negative"]

# Формат каждой строки:
# бренд | тональность | тип | текст
# Все сообщения — синтетические примеры.

NEW_DATA = """
Apple|positive|personal_experience|После переезда настроила новый MacBook за несколько минут: все нужные файлы уже были в iCloud. Очень удобно.
Apple|positive|negation|Думал, что AirPods будут постоянно выпадать, но ошибся: сидят отлично даже во время тренировки.
Apple|positive|qualified_positive|Цены у Apple кусаются, зато после трёх лет использования мой iPad работает так же плавно, как в первый день.
Apple|positive|comparison|Раньше пользовался планшетом Samsung, а теперь перешёл на Apple iPad. Рисовать стилусом стало намного приятнее.
Apple|neutral|question|Кто-нибудь подключал внешний SSD к MacBook от Apple через USB-C?
Apple|neutral|factual|В настройках iPhone от Apple можно посмотреть состояние аккумулятора.
Apple|neutral|comparison_question|Выбираю между ноутбуками Apple и Huawei. Какие у них варианты объёма оперативной памяти?
Apple|neutral|information|На сайте Apple опубликована инструкция по переносу данных со старого устройства.
Apple|negative|sarcasm|Вот это забота Apple: чтобы освободить память, пришлось удалить половину приложений. Просто прекрасно.
Apple|negative|technical_issue|После подключения к автомобилю мой iPhone от Apple сам отключает Bluetooth каждые десять минут.
Apple|negative|service_issue|Обратился в сервис Apple из-за неисправной кнопки, а диагностику переносили уже два раза. Очень неприятно.
Apple|negative|qualified_negative|Мне нравится дизайн MacBook, но вентилятор постоянно шумит даже при обычной работе. Покупкой разочарован.

Samsung|positive|personal_experience|Смартфон Samsung пережил случайное падение со стола без единой царапины. Приятно удивлён качеством сборки.
Samsung|positive|comparison|Снимал концерт на Samsung и на старый Xiaomi. У Samsung звук на записи получился заметно чище.
Samsung|positive|negation|Не верил, что складной экран Samsung окажется удобным, но теперь постоянно использую его для чтения.
Samsung|positive|qualified_positive|Пульт телевизора Samsung непривычный, зато сам телевизор показывает потрясающую картинку.
Samsung|neutral|question|Подскажите, поддерживает ли планшет Samsung одновременное подключение клавиатуры и мыши?
Samsung|neutral|information|На странице Samsung размещён список совместимых аксессуаров для планшетов.
Samsung|neutral|comparison_question|У Samsung и Xiaomi есть версии смартфонов с памятью 256 ГБ? Сравниваю характеристики.
Samsung|neutral|factual|В настройках телевизора Samsung предусмотрен выбор языка интерфейса.
Samsung|negative|technical_issue|Планшет Samsung иногда перестаёт реагировать на касания. Приходится перезапускать устройство.
Samsung|negative|sarcasm|Спасибо Samsung за новый интерфейс: нужную настройку теперь ищу по двадцать минут.
Samsung|negative|personal_experience|Купил телевизор Samsung, а через неделю появились полосы на экране. Очень обидно.
Samsung|negative|comparison|После старого Huawei мой Samsung стал намного чаще терять подключение к домашнему Wi-Fi. Не ожидал такого.

Xiaomi|positive|personal_experience|Умная лампа Xiaomi подключилась к домашней сети с первого раза. Теперь включаю свет по расписанию, удобно.
Xiaomi|positive|qualified_positive|У Xiaomi не самая красивая оболочка, но смартфон быстрый и не разряжается за день. Покупкой доволен.
Xiaomi|positive|negation|Сначала сомневался в качестве недорогих наушников Xiaomi, а они оказались очень достойными по звуку.
Xiaomi|positive|comparison|Сменил старый Huawei на Xiaomi: приложения открываются быстрее, а фотографировать стало приятнее.
Xiaomi|neutral|question|Какие модели умных розеток совместимы с приложением Xiaomi Home?
Xiaomi|neutral|factual|В инструкции Xiaomi указано, как выполнить сброс устройства до заводских настроек.
Xiaomi|neutral|information|На официальном сайте Xiaomi опубликован перечень доступных цветовых вариантов смартфона.
Xiaomi|neutral|comparison_question|Планирую сравнить Xiaomi и Samsung по весу и размерам корпуса. Где удобнее посмотреть таблицы характеристик?
Xiaomi|negative|technical_issue|Робот-пылесос Xiaomi постоянно теряет карту квартиры. Каждый раз приходится настраивать всё заново.
Xiaomi|negative|sarcasm|Как же удобно, Xiaomi: приложение умного дома снова вылетело именно тогда, когда понадобилось выключить свет.
Xiaomi|negative|personal_experience|На моём Xiaomi кнопка громкости начала западать через два месяца. Качество совсем не радует.
Xiaomi|negative|qualified_negative|К смартфону Xiaomi почти нет претензий, но встроенная реклама окончательно испортила впечатление.

Huawei|positive|personal_experience|Планшет Huawei помогает делать заметки прямо на лекциях. Стилус работает точно, учиться стало удобнее.
Huawei|positive|negation|Боялась, что наушники Huawei быстро разрядятся в поездке, но заряда хватило на весь день.
Huawei|positive|comparison|Сравнивал снимки с двух телефонов, и у Huawei портреты получились гораздо естественнее. Очень понравилось.
Huawei|positive|qualified_positive|У часов Huawei не самое удобное меню, зато тренировки записываются стабильно. Покупкой доволен.
Huawei|neutral|question|Можно ли подключить беспроводную клавиатуру к планшету Huawei?
Huawei|neutral|information|Huawei разместила инструкцию по настройке резервного копирования данных.
Huawei|neutral|factual|На странице устройства Huawei перечислены поддерживаемые стандарты Wi-Fi.
Huawei|neutral|comparison_question|Подскажите, одинаковый ли размер экрана у новых планшетов Huawei и Samsung?
Huawei|negative|technical_issue|Ноутбук Huawei перестал видеть домашний принтер после обновления системы. Очень неудобно.
Huawei|negative|sarcasm|Прекрасная синхронизация Huawei: заметки с телефона появились на планшете только на следующий день.
Huawei|negative|personal_experience|На моём Huawei разблокировка по лицу часто не срабатывает даже при хорошем освещении. Раздражает.
Huawei|negative|qualified_negative|У часов Huawei хороший экран, но уведомления регулярно пропадают. Из-за этого не могу ими нормально пользоваться.
"""


def normalize(text):
    return " ".join(text.casefold().split())


def main():
    if not CATALOG.is_file():
        raise FileNotFoundError(f"Каталог не найден: {CATALOG}")

    with CATALOG.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        existing = list(reader)

    # Предотвращаем случайный повторный запуск.
    if len(existing) != 72:
        raise ValueError(
            f"Ожидалось 72 сценария, найдено {len(existing)}. "
            "Каталог не изменён."
        )

    if any(row["review_status"] != "approved" for row in existing):
        raise ValueError(
            "Не все исходные 72 сценария одобрены."
        )

    new_scenarios = []

    for line in NEW_DATA.strip().splitlines():
        if not line.strip():
            continue
        brand, sentiment, kind, text = [
            part.strip() for part in line.split("|", 3)
        ]

        if brand not in BRANDS or sentiment not in LABELS:
            raise ValueError(f"Некорректная запись: {line}")

        new_scenarios.append((brand, sentiment, kind, text))

    if len(new_scenarios) != 48:
        raise ValueError(
            f"Ожидалось 48 новых сценариев, "
            f"получено {len(new_scenarios)}"
        )

    distribution = Counter(
        (brand, sentiment)
        for brand, sentiment, _, _ in new_scenarios
    )

    for brand in BRANDS:
        for sentiment in LABELS:
            if distribution[(brand, sentiment)] != 4:
                raise ValueError(
                    f"Неверное количество для {brand}/{sentiment}"
                )

    rows = existing.copy()

    for index, (brand, sentiment, kind, text) in enumerate(
        new_scenarios, start=73
    ):
        rows.append({
            "scenario_id": f"scenario_{index:03d}",
            "brand": brand,
            "sentiment": sentiment,
            "scenario_type": kind,
            "base_text": text,
            "review_status": "pending",
            "review_comment": "",
        })

    ids = [row["scenario_id"] for row in rows]
    texts = [normalize(row["base_text"]) for row in rows]

    if len(set(ids)) != len(rows):
        raise ValueError("Повторные идентификаторы сценариев.")

    if len(set(texts)) != len(rows):
        raise ValueError("Обнаружены повторяющиеся тексты.")

    # Сначала пишем временный файл, затем заменяем каталог.
    temp_path = CATALOG.with_suffix(".tmp")

    with temp_path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    os.replace(temp_path, CATALOG)

    print("Каталог успешно расширен!")
    print(f"Всего сценариев: {len(rows)}")
    print("Одобрено: 72")
    print("Новых на проверку: 48")

    print("\nРаспределение новых сценариев:")
    for brand in BRANDS:
        print(
            brand,
            {
                label: distribution[(brand, label)]
                for label in LABELS
            }
        )


if __name__ == "__main__":
    main()
