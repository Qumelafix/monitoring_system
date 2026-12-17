import csv
import os
from collections import Counter
from pathlib import Path

CATALOG = Path("data/raw/scenario_catalog.csv")
BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = ["positive", "neutral", "negative"]

# Формат: бренд | тональность | тип | текст.
# Пустые строки игнорируются.
NEW_DATA = """
Apple|positive|experience|На MacBook от Apple обработала большую пачку фотографий без зависаний. Работать стало заметно приятнее.
Apple|positive|concession|Не думал, что распознавание текста на фото у Apple окажется полезным, а теперь копирую заметки с доски за секунды.
Apple|positive|comparison|После планшета Huawei пересел на iPad от Apple: стилус точнее реагирует на мелкие штрихи. Для рисования супер.
Apple|positive|short|У Apple режим фокусирования реально спасает от бесконечных уведомлений. Наконец могу спокойно учиться.
Apple|neutral|question|Кто знает, где посмотреть срок гарантии Apple Pencil по серийному номеру?
Apple|neutral|factual|В настройках учётной записи Apple отображается список подключённых устройств.
Apple|neutral|comparison_question|Сверяю размеры iPad от Apple и планшета Samsung. Есть сравнительная таблица диагоналей?
Apple|neutral|information|В сообществе выложили перечень моделей Apple iPhone, для которых доступно обновление системы.
Apple|negative|technical_issue|Мой Apple Pencil теряет соединение посреди заметки, и часть линий просто не появляется. Очень мешает.
Apple|negative|sarcasm|Обожаю такие сюрпризы от Apple: после обновления уведомления стали приходить без звука. Спасибо, конечно.
Apple|negative|service_issue|Поддержка Apple уже третью неделю просит повторить одни и те же действия, а проблему так и не решили.
Apple|negative|qualified_negative|Экран MacBook от Apple хороший, но после нескольких месяцев клавиши начали залипать. Для работы это кошмар.

Samsung|positive|experience|Подключил Samsung к монитору через DeX и спокойно отредактировал документы без ноутбука. Удобная штука.
Samsung|positive|accessibility|У Samsung получилось так настроить увеличение шрифта, что бабушка теперь сама читает сообщения. Очень радует.
Samsung|positive|comparison|В отличие от моего старого Apple, на Samsung удобно пользоваться двумя приложениями одновременно. Прямо то, что искал.
Samsung|positive|short|У Samsung Buds переключение между устройствами сработало сразу. Мелочь, а приятно.
Samsung|neutral|question|Где в настройках Samsung можно посмотреть дату последнего резервного копирования?
Samsung|neutral|factual|Для телевизоров Samsung предусмотрены разные диагонали одной серии.
Samsung|neutral|comparison_question|Есть ли у Samsung Galaxy Tab слот для карты памяти, как у некоторых планшетов Xiaomi?
Samsung|neutral|information|На форуме Samsung опубликовали таблицу совместимости часов и смартфонов.
Samsung|negative|technical_issue|Через Samsung Galaxy Buds мой голос на звонках звучит как из бочки. Собеседники постоянно переспрашивают.
Samsung|negative|sarcasm|Очень вовремя, Samsung: пульт телевизора перестал реагировать прямо во время настройки. Чудесно.
Samsung|negative|experience|После синхронизации на Samsung часть фотографий оказалась продублирована по три раза. Пришлось чистить вручную.
Samsung|negative|qualified_negative|Samsung быстро открывает приложения, спору нет, но связь в лифте пропадает каждый день. Покупкой недоволен.

Xiaomi|positive|experience|Очиститель воздуха Xiaomi сам повысил мощность, когда на кухне что-то подгорело. Полезная автоматика.
Xiaomi|positive|negation|Не ожидала ничего особенного от браслета Xiaomi, а вибробудильник оказался очень удобным.
Xiaomi|positive|comparison|Старая камера Huawei тормозила при просмотре записи, а камера Xiaomi открывает архив почти сразу. Довольна заменой.
Xiaomi|positive|short|Увлажнитель Xiaomi тихий даже ночью. Наконец можно спать без гудения рядом с кроватью.
Xiaomi|neutral|question|Можно ли объединить датчик температуры Xiaomi и умную розетку в одном сценарии автоматизации?
Xiaomi|neutral|factual|В приложении Xiaomi Home есть раздел со списком добавленных устройств.
Xiaomi|neutral|information|Xiaomi разместила инструкцию по замене фильтра в очистителе воздуха.
Xiaomi|neutral|comparison_question|Кто сверял размеры фитнес-браслетов Xiaomi и Huawei? Интересуют цифры в миллиметрах.
Xiaomi|negative|technical_issue|Умные весы Xiaomi теряют историю измерений после синхронизации. Зачем тогда вообще приложение?
Xiaomi|negative|sarcasm|Спасибо Xiaomi за «умную» камеру: предупреждение о движении пришло спустя полчаса. Очень актуально.
Xiaomi|negative|experience|После обновления Xiaomi исчез виджет погоды, а вернуть его обычным способом не получается. Раздражает.
Xiaomi|negative|qualified_negative|Робот-пылесос Xiaomi убирает неплохо, но постоянно застревает на одном и том же коврике. Уже надоело его спасать.

Huawei|positive|experience|Наушники Huawei сами переключаются с ноутбука на телефон при входящем звонке. Для работы очень удобно.
Huawei|positive|qualified_positive|У планшета Huawei простоватые динамики, зато писать конспекты стилусом одно удовольствие.
Huawei|positive|comparison|С моими прежними часами Samsung приходилось искать зарядку чаще, а Huawei спокойно хватает на несколько дней. Рад покупке.
Huawei|positive|short|Роутер Huawei держит связь даже в дальней комнате. Наконец видеозвонки не обрываются.
Huawei|neutral|question|Где найти список клавиатур, совместимых с планшетом Huawei?
Huawei|neutral|factual|В приложении Huawei Health предусмотрен раздел с историей тренировок.
Huawei|neutral|comparison_question|Какой размер корпуса у Huawei Watch по сравнению с Samsung Galaxy Watch? Нужны характеристики.
Huawei|neutral|information|На странице поддержки Huawei появилась инструкция по подключению внешнего монитора.
Huawei|negative|technical_issue|После обновления роутер Huawei сбрасывает часть настроек сети. Приходится каждый раз всё вводить заново.
Huawei|negative|sarcasm|Шикарно, Huawei: мои FreeBuds решили отключаться ровно посреди совещаний. Просто мечта.
Huawei|negative|experience|Часы Huawei регулярно записывают лишние круги в бассейне. Статистике тренировок теперь не верю.
Huawei|negative|qualified_negative|Экран планшета Huawei мне нравится, но экспорт заметок в PDF постоянно завершается ошибкой. Очень неудобно.
"""


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def main():
    if not CATALOG.is_file():
        raise FileNotFoundError(f"Каталог не найден: {CATALOG}")

    with CATALOG.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        existing = list(reader)

    if len(existing) != 120:
        raise ValueError(
            f"Ожидалось 120 сценариев, найдено {len(existing)}. Каталог не изменён."
        )
    if any(row["review_status"] != "approved" for row in existing):
        raise ValueError("Не все предыдущие сценарии одобрены")
    if existing[-1]["scenario_id"] != "scenario_120":
        raise ValueError("Неожиданный последний идентификатор сценария")

    new_scenarios = []
    for line in NEW_DATA.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split("|", 3)]
        if len(parts) != 4:
            raise ValueError(f"Строка не содержит четыре поля: {line!r}")
        brand, sentiment, scenario_type, text = parts
        if brand not in BRANDS or sentiment not in LABELS or not scenario_type or not text:
            raise ValueError(f"Некорректный сценарий: {line!r}")
        new_scenarios.append((brand, sentiment, scenario_type, text))

    distribution = Counter(
        (brand, sentiment) for brand, sentiment, _, _ in new_scenarios
    )
    if len(new_scenarios) != 48 or any(
        distribution[(brand, label)] != 4
        for brand in BRANDS for label in LABELS
    ):
        raise ValueError(f"Неверное количество или распределение: {distribution}")

    rows = list(existing)
    for index, (brand, sentiment, scenario_type, text) in enumerate(new_scenarios, 121):
        rows.append({
            "scenario_id": f"scenario_{index:03d}",
            "brand": brand,
            "sentiment": sentiment,
            "scenario_type": scenario_type,
            "base_text": text,
            "review_status": "pending",
            "review_comment": "",
        })

    ids = [row["scenario_id"] for row in rows]
    texts = [normalize(row["base_text"]) for row in rows]
    if len(ids) != len(set(ids)) or len(texts) != len(set(texts)):
        raise ValueError("Повторяющиеся идентификаторы или тексты")
    if set(columns or []) != set(rows[0]):
        raise ValueError("Неожиданная структура исходного каталога")

    temp_path = CATALOG.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp_path, CATALOG)

    print("Каталог успешно расширен!")
    print(f"Всего сценариев: {len(rows)}")
    print("Одобрено: 120")
    print("Новых на проверку: 48")
    for brand in BRANDS:
        print(brand, {label: distribution[(brand, label)] for label in LABELS})


if __name__ == "__main__":
    main()
