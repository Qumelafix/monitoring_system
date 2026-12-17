#!/usr/bin/env python3
"""Add 72 original scenarios to an approved 168-row sentiment scenario catalog.

Run from the monitoring_system repository root:
    python3 scripts/add_scenarios_to_240.py

Does not overwrite the existing catalog unless all validation checks pass.
"""

import csv
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

CATALOG_PATH = Path("data/raw/scenario_catalog.csv")
BRANDS = ("Apple", "Samsung", "Xiaomi", "Huawei")
LABELS = ("positive", "neutral", "negative")
REQUIRED_COLUMNS = (
    "scenario_id", "brand", "sentiment", "scenario_type", "base_text",
    "review_status", "review_comment",
)

# 6 new, separately written situations for every (brand, sentiment) pair.
# delimiter: brand | sentiment | scenario_type | base_text
# These texts are synthetic examples, not records from real social networks.
NEW_DATA = """
Apple|positive|accessibility|Помогал дедушке настроить iPhone: крупный шрифт и голосовое управление реально облегчили ему жизнь. Apple, за это уважение.
Apple|positive|everyday_use|Села в поезд без интернета, а скачанные книги на Apple iPad открылись без вопросов. Маленькая вещь, но как же удобно.
Apple|positive|qualified_positive|Заряжать Apple Watch каждый день не люблю, зато напоминания о встречах спасают меня постоянно. Часы оставлю.
Apple|positive|workflow|Переключаться между MacBook и iPhone для звонков оказалось неожиданно удобно — экосистема Apple мне зашла.
Apple|positive|informal|Думала, Apple AirPods — это просто дорогие наушники, но микрофон в шумном офисе оказался огонь. Не зря купила.
Apple|positive|long_term|Мой старый iPad пережил несколько переездов и до сих пор подходит для учёбы. За надёжность Apple плюс.
Apple|neutral|purchase_question|Для iPhone от Apple нужна отдельная зарядка с USB-C или подойдёт адаптер от прошлого телефона?
Apple|neutral|specification|В характеристиках Apple Watch указаны размеры корпуса и варианты ремешков.
Apple|neutral|availability|На витрине магазина появились восстановленные устройства Apple с отдельной гарантией.
Apple|neutral|setup_question|Как включить семейный доступ к покупкам на устройствах Apple?
Apple|neutral|comparison_request|Есть таблица с размерами iPad от Apple и планшетов Samsung? Хочу сравнить перед покупкой.
Apple|neutral|announcement|Apple разместила инструкцию по экспорту фотографий из облака на компьютер.
Apple|negative|accessory_issue|Провод для зарядки iPad от Apple начал отходить от разъёма через месяц, приходится искать положение, в котором заряд идёт.
Apple|negative|sarcasm|Обожаю сюрпризы Apple: открыл ноутбук перед созвоном, а обновление решило устанавливаться прямо сейчас 🙃
Apple|negative|qualified_negative|Всё устраивало в Apple Watch, пока часы не начали пропускать уведомления о звонках. Теперь пользы от них гораздо меньше.
Apple|negative|privacy_annoyance|iPhone от Apple каждую неделю просит заново подтвердить доступ к нужному приложению. Уже надоело разбираться с настройками.
Apple|negative|battery|Мой MacBook от Apple внезапно выключается при оставшихся двадцати процентах батареи. Для работы это катастрофа.
Apple|negative|comparison|Писать длинные заметки на старом Samsung было проще, а на iPhone от Apple автозамена постоянно портит текст. Раздражает.

Samsung|positive|repairability|На Samsung быстро заменили повреждённый экран, и телефон снова как новый. Остался доволен обслуживанием.
Samsung|positive|family|Настроил телевизор Samsung родителям: каналы нашли сами, меню оказалось понятным. Отличная покупка для них.
Samsung|positive|creative_use|Рисую на планшете Samsung в дороге: перо не лагает, линии получаются аккуратными. Очень нравится.
Samsung|positive|negation|Боялась, что большой Samsung будет неудобен одной рукой, но жесты управления оказались очень продуманными.
Samsung|positive|comparison|Мои старые наушники Huawei постоянно теряли связь, а с Samsung музыка не прерывается даже в метро. Наконец-то.
Samsung|positive|informal|Умные часы Samsung точно показывают маршрут пробежки. Для моего режима тренировок просто находка 💚
Samsung|neutral|specification|В описании холодильника Samsung указаны габариты и количество полок.
Samsung|neutral|question|Можно ли вывести изображение с телефона Samsung на монитор через кабель?
Samsung|neutral|announcement|Samsung опубликовала руководство по переносу контактов между телефонами.
Samsung|neutral|comparison_request|Ищу размеры корпусов часов Samsung и Huawei, чтобы выбрать ремешок.
Samsung|neutral|repair_question|Кто знает, где посмотреть номер модели телевизора Samsung в системном меню?
Samsung|neutral|stock_information|В одном магазине доступны две комплектации планшета Samsung с разным объёмом памяти.
Samsung|negative|accessibility|После обновления Samsung убрал привычный жест увеличения текста, теперь маме трудно читать сообщения.
Samsung|negative|sarcasm|Прекрасно, Samsung: телевизор сам отключается ровно на самой интересной сцене. Очень «удобно».
Samsung|negative|camera_issue|На моём Samsung видео получается с рывками даже при хорошем свете, хотя телефон покупал именно ради съёмки.
Samsung|negative|qualified_negative|Картинка у монитора Samsung отличная, но подставка скрипит и экран заметно качается при печати. Портит впечатление.
Samsung|negative|connectivity|Часы Samsung каждый вечер теряют соединение с телефоном, и уведомления приходится настраивать заново.
Samsung|negative|support|Поддержка Samsung трижды обещала перезвонить по гарантии и так и не связалась со мной. Неприятный опыт.

Xiaomi|positive|smart_home|Подключила датчик протечки Xiaomi и впервые спокойно уехала в отпуск: уведомления приходят сразу. Полезная штука.
Xiaomi|positive|qualified_positive|У телевизора Xiaomi не самый быстрый пульт, зато картинка и звук для этой цены отличные. Покупкой довольны.
Xiaomi|positive|sports|Браслет Xiaomi не мешает спать и аккуратно записывает тренировки. Ношу каждый день без раздражения.
Xiaomi|positive|negation|Не ожидал ничего особенного от бюджетного Xiaomi, а он спокойно тянет навигацию и видеозвонки. Приятно удивлён.
Xiaomi|positive|long_term|Электросамокат Xiaomi откатал второй сезон без поломок. Для ежедневной дороги на работу оказался удачной покупкой.
Xiaomi|positive|comparison|Перешла с прежнего Huawei на Xiaomi и заметила, что навигатор быстрее определяет маршрут. Очень удобно в поездках.
Xiaomi|neutral|instructions|В приложении Xiaomi Home можно посмотреть список подключённых устройств.
Xiaomi|neutral|compatibility_question|Подойдёт ли ремешок от старого браслета Xiaomi к новой версии?
Xiaomi|neutral|product_details|На упаковке роутера Xiaomi перечислены частотные диапазоны Wi-Fi.
Xiaomi|neutral|community_question|Кто пользуется очистителем воздуха Xiaomi? Какие размеры у сменного фильтра?
Xiaomi|neutral|stock_information|В местном магазине появились версии Xiaomi с двумя вариантами цвета корпуса.
Xiaomi|neutral|comparison_request|Есть ли подробная таблица характеристик планшетов Xiaomi и Apple без рекламных описаний?
Xiaomi|negative|smart_home|Умная розетка Xiaomi перестаёт выполнять расписание после отключения электричества. Не могу на неё положиться.
Xiaomi|negative|sarcasm|Спасибо Xiaomi за «умный» чайник: приложение считает, что он офлайн, пока вода уже кипит. Гениально.
Xiaomi|negative|screen_issue|На экране моего Xiaomi появились светлые пятна по краям спустя три месяца. Совсем не такого качества ждал.
Xiaomi|negative|qualified_negative|Звук у телевизора Xiaomi неплохой, но меню открывается так медленно, что иногда проще выключить его.
Xiaomi|negative|fitness_issue|Браслет Xiaomi дважды потерял запись тренировки, хотя заряд был полный. Для спорта бесполезно.
Xiaomi|negative|comparison|Пылесос Samsung лучше объезжал провода, а Xiaomi регулярно застревает под стулом. Покупкой недоволен.

Huawei|positive|remote_work|На ноутбуке Huawei удобно работать в поезде: экран не бликует, а заряд держится до конца поездки. Доволен.
Huawei|positive|family|Купила бабушке планшет Huawei, и она быстро освоила видеозвонки. Интерфейс оказался понятным.
Huawei|positive|negation|Сначала сомневался в камере Huawei, но снимки на концерте вышли неожиданно чёткими. Очень рад.
Huawei|positive|qualified_positive|У часов Huawei мало циферблатов на мой вкус, зато заряд держится долго и датчики работают стабильно.
Huawei|positive|comparison|После старого Xiaomi мой новый Huawei гораздо лучше ловит сеть за городом. Наконец могу нормально созваниваться.
Huawei|positive|personal_experience|С наушниками Huawei стало комфортно работать в коворкинге: шум почти не отвлекает. Отличное шумоподавление.
Huawei|neutral|question|Как проверить версию прошивки на роутере Huawei через настройки?
Huawei|neutral|product_details|В спецификации ноутбука Huawei указаны порты и тип матрицы экрана.
Huawei|neutral|announcement|Huawei выпустила руководство по подключению часов к смартфону.
Huawei|neutral|comparison_request|Какие размеры экрана у планшетов Huawei и Xiaomi одного ценового сегмента?
Huawei|neutral|availability|В каталоге магазина появилась версия Huawei с увеличенным объёмом памяти.
Huawei|neutral|instructions|На странице поддержки Huawei есть инструкция по резервному копированию контактов.
Huawei|negative|battery|Планшет Huawei стал терять заряд за ночь, хотя почти все приложения закрыты. Очень расстраивает.
Huawei|negative|sarcasm|Большое спасибо Huawei: часы показывают уведомления только после того, как я сам открываю телефон 🙃
Huawei|negative|qualified_negative|Сборка роутера Huawei хорошая, но связь отваливается несколько раз в день. Для удалённой работы не подходит.
Huawei|negative|headphones_issue|У наушников Huawei левый вкладыш иногда становится заметно тише правого. Слушать музыку неприятно.
Huawei|negative|comparison|Старый Samsung подключался к машине без проблем, а мой Huawei постоянно сбрасывает Bluetooth. Уже устал.
Huawei|negative|support|Отправил в поддержку Huawei видео с неисправностью, но уже неделю получаю одинаковые шаблонные ответы. Разочарован.
"""


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def main() -> None:
    if not CATALOG_PATH.is_file():
        raise SystemExit(f"Файл не найден: {CATALOG_PATH}")

    with CATALOG_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        original = list(reader)

    if any(col not in columns for col in REQUIRED_COLUMNS):
        raise SystemExit("В каталоге отсутствуют обязательные столбцы. Ничего не изменено.")

    if len(original) != 168:
        raise SystemExit(
            f"Ожидалось 168 одобренных сценариев, найдено {len(original)}. "
            "Каталог не изменён. Сообщите результат координатору."
        )

    if any(row["review_status"] != "approved" for row in original):
        raise SystemExit("Не все исходные 168 сценариев одобрены. Каталог не изменён.")

    expected_ids = [f"scenario_{i:03d}" for i in range(1, 169)]
    if [row["scenario_id"] for row in original] != expected_ids:
        raise SystemExit("Последовательность исходных ID отличается от ожидаемой.")

    parsed = []
    for line_number, raw_line in enumerate(NEW_DATA.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = [part.strip() for part in line.split("|", 3)]
        if len(fields) != 4:
            raise SystemExit(f"Некорректная строка новых данных {line_number}.")
        brand, label, kind, text = fields
        if brand not in BRANDS or label not in LABELS or not kind or not text:
            raise SystemExit(f"Неверные поля в строке {line_number}.")
        if brand.casefold() not in text.casefold():
            raise SystemExit(f"Бренд отсутствует в тексте строки {line_number}.")
        parsed.append((brand, label, kind, text))

    if len(parsed) != 72:
        raise SystemExit(f"Ожидалось 72 новых сценария, найдено {len(parsed)}.")

    counts = Counter((brand, label) for brand, label, _, _ in parsed)
    for brand in BRANDS:
        for label in LABELS:
            if counts[(brand, label)] != 6:
                raise SystemExit(f"Неверное распределение: {brand}/{label} = {counts[(brand, label)]}")

    additions = []
    for index, (brand, label, kind, text) in enumerate(parsed, start=169):
        additions.append({
            "scenario_id": f"scenario_{index:03d}",
            "brand": brand,
            "sentiment": label,
            "scenario_type": kind,
            "base_text": text,
            "review_status": "pending",
            "review_comment": "",
        })

    combined = original + additions
    all_ids = [row["scenario_id"] for row in combined]
    all_texts = [normalized(row["base_text"]) for row in combined]
    if len(set(all_ids)) != 240 or len(set(all_texts)) != 240:
        raise SystemExit("Обнаружены повторные ID или точные повторы текста. Каталог не изменён.")

    total_counts = Counter((row["brand"], row["sentiment"]) for row in combined)
    if any(total_counts[(brand, label)] != 20 for brand in BRANDS for label in LABELS):
        raise SystemExit("В итоговом каталоге нарушен баланс классов.")

    # Validate every condition before writing. Atomically replace on success.
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix="scenario_catalog_", suffix=".tmp", dir=CATALOG_PATH.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(combined)
        os.replace(temp_name, CATALOG_PATH)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    print("Каталог успешно расширен!")
    print(f"Всего сценариев: {len(combined)}")
    print("Одобрено: 168")
    print("Ожидают смысловой проверки: 72")
    print(f"Последний ID: {combined[-1]['scenario_id']}")
    print("Распределение: по 20 сценариев для каждого бренда и класса.")
    print("Каталог: data/raw/scenario_catalog.csv")


if __name__ == "__main__":
    main()
