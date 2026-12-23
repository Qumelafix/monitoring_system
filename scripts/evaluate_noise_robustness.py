#!/usr/bin/env python3
"""Дополнительный эксперимент: устойчивость зафиксированных моделей к шуму.

Исполнитель: ML-инженер.
Из корня monitoring_system:
    python scripts/evaluate_noise_robustness.py --check
    python scripts/evaluate_noise_robustness.py --run

24 вручную составленных случая (по 8 на класс) x 4 варианта = 96 сообщений.
Это дополнительный стресс-тест, не повторная оценка test.csv.
Никаких изменений train/val/test, модели, few-shot-примеров, промптов.
"""
from __future__ import annotations

import argparse
import ast
import importlib.metadata
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
MODEL = ROOT / "models" / "baseline_tfidf_lr.joblib"
FROZEN_EXAMPLES = DOCS / "qwen_few_shot_examples.json"
PRED_CSV = DATA / "noise_robustness_current_predictions.csv"
METRICS_JSON = DOCS / "noise_robustness_current_metrics.json"
REPORT_MD = DOCS / "noise_robustness_current_report.md"
CONTEXT_JSON = DOCS / "noise_robustness_current_context.json"
LABELS = ("negative", "neutral", "positive")
VARIANTS = ("clean", "typos", "noise", "unusual")
EXAMPLE_IDS = ("S002_V0", "S028_V0", "S013_V0", "S022_V0", "S016_V0", "S034_V0")
CSV_FIELDS = ("id", "base_id", "variant", "brand", "true_sentiment", "text",
              "baseline_prediction", "qwen_prediction", "qwen_elapsed_seconds", "qwen_error")

# id, brand, gold sentiment, unmodified, minor typo, formatting/hashtags/noise,
# meaning-preserving but atypical or colloquial phrasing.
# Stress cases are checked for exact text overlap with train/val/test.
CASES = [
    ("P01", "Apple", "positive",
     "На Apple iPad заметки открываются мгновенно, учиться с ним стало удобнее.",
     "На Apple iPad заметки открываються мгновенно, учиться с ним стало удобнее.",
     "На Apple iPad заметки открываются мгновенно, учиться с ним стало удобнее! #учёба ✨",
     "Айпад Apple для лекций — просто находка, всё под рукой."),
    ("P02", "Samsung", "positive",
     "Фото на Samsung получаются чёткими даже вечером, покупкой доволен.",
     "Фото на Samsung получаються чёткими даже вечером, покупкой доволен.",
     "Фото на Samsung получаются чёткими даже вечером, покупкой доволен!!! 📸 #смартфон",
     "Снимаю вечером на Samsung, а кадры такие, будто света вдвое больше. Кайф."),
    ("P03", "Xiaomi", "positive",
     "У Xiaomi заряд держится дольше, чем я ожидал, удобно брать в поездки.",
     "У Xiaomi заряд держиться дольше, чем я ожидал, удобно брать в поездки.",
     "У Xiaomi заряд держится дольше, чем я ожидал, удобно брать в поездки. #дорога 🚆",
     "У Xiaomi батарейка — зверь, весь день без розетки."),
    ("P04", "Huawei", "positive",
     "Наушники Huawei не давят на уши, звук приятный даже после часа музыки.",
     "Наушники Huawei не давят на ушы, звук приятный даже после часа музыки.",
     "Наушники Huawei не давят на уши, звук приятный даже после часа музыки! 🎧 #музыка",
     "Huawei с этими наушниками попали в точку: и звук классный, и уши отдыхают."),
    ("P05", "Apple", "positive",
     "После обновления мой MacBook от Apple стал быстрее запускать программы.",
     "После обновления мой MacBook от Apple стал быстре запускать программы.",
     "После обновления мой MacBook от Apple стал быстрее запускать программы!!! #macbook",
     "Макбук Apple после апдейта буквально ожил — окна летают."),
    ("P06", "Samsung", "positive",
     "Планшет Samsung удобно держать одной рукой, читать с него приятно.",
     "Планшет Samsung удобно держать одной руко, читать с него приятно.",
     "Планшет Samsung удобно держать одной рукой, читать с него приятно :) #чтение",
     "У Samsung планшет оказался прямо то, что надо для чтения — лёгкий и удобный."),
    ("P07", "Xiaomi", "positive",
     "Датчик Xiaomi стабильно отправляет показания, автоматизация дома срабатывает вовремя.",
     "Датчик Xiaomi стабильно отправляет покозания, автоматизация дома срабатывает вовремя.",
     "Датчик Xiaomi стабильно отправляет показания, автоматизация дома срабатывает вовремя. #умныйдом ✅",
     "С Xiaomi умный дом наконец ведёт себя умно: сценарии не тормозят, всё вовремя."),
    ("P08", "Huawei", "positive",
     "Экран Huawei яркий на улице, карты хорошо видны даже на солнце.",
     "Экран Huawei яркий на улице, карты харашо видны даже на солнце.",
     "Экран Huawei яркий на улице, карты хорошо видны даже на солнце!!! ☀️ #навигация",
     "Под солнцем экран Huawei не слепнет — хоть навигацию нормально читаю."),
    ("N01", "Apple", "neutral",
     "В новой версии iOS от Apple добавили отдельный пункт настройки виджетов.",
     "В новой версии iOS от Apple добовили отдельный пункт настройки виджетов.",
     "В новой версии iOS от Apple добавили отдельный пункт настройки виджетов. #обновление 📱",
     "В iOS Apple пункт с виджетами теперь вынесен в отдельное меню."),
    ("N02", "Samsung", "neutral",
     "Samsung анонсировала выпуск двух моделей планшетов в следующем квартале.",
     "Samsung анонсировала выпуск двух маделей планшетов в следующем квартале.",
     "Samsung анонсировала выпуск двух моделей планшетов в следующем квартале. #новости",
     "По новостям, у Samsung в следующем квартале выйдет пара планшетов."),
    ("N03", "Xiaomi", "neutral",
     "Приложение Xiaomi отображает версию прошивки в разделе сведений об устройстве.",
     "Приложение Xiaomi отображает версию прашивки в разделе сведений об устройстве.",
     "Приложение Xiaomi отображает версию прошивки в разделе сведений об устройстве. #инструкция 🔎",
     "В карточке устройства Xiaomi нашёл номер прошивки, он там прямо указан."),
    ("N04", "Huawei", "neutral",
     "В магазине появился новый чехол для планшета Huawei в двух цветах.",
     "В магазине появился новый чехол для планшета Huawei в двух цветох.",
     "В магазине появился новый чехол для планшета Huawei в двух цветах. #товары",
     "К планшетам Huawei привезли чехлы: доступны две расцветки."),
    ("N05", "Apple", "neutral",
     "Кто знает, поддерживает ли iPad Apple внешний монитор через USB-C?",
     "Кто знает, поддержывает ли iPad Apple внешний монитор через USB-C?",
     "Кто знает, поддерживает ли iPad Apple внешний монитор через USB-C??? #вопрос ❔",
     "Есть у кого опыт: iPad Apple можно вывести на внешний экран по USB-C?"),
    ("N06", "Samsung", "neutral",
     "На сайте Samsung опубликованы размеры нового телевизора и перечень разъёмов.",
     "На сайте Samsung опубликованы размеры нового телевизора и перечень разьемов.",
     "На сайте Samsung опубликованы размеры нового телевизора и перечень разъёмов. #характеристики",
     "У Samsung уже выложили габариты телевизора и список портов."),
    ("N07", "Xiaomi", "neutral",
     "Доступен ли датчик движения Xiaomi для заказа в Минске?",
     "Доступен ли датчик движения Xiaomi для закаща в Минске?",
     "Доступен ли датчик движения Xiaomi для заказа в Минске??? #вопрос",
     "Кто в курсе, датчик Xiaomi сейчас можно заказать в Минск?"),
    ("N08", "Huawei", "neutral",
     "Huawei опубликовала список устройств, которые получат обновление оболочки.",
     "Huawei опубликовала список устройств, которые получат обнавление оболочки.",
     "Huawei опубликовала список устройств, которые получат обновление оболочки. #новость",
     "У Huawei появился перечень гаджетов для следующей версии оболочки."),
    ("M01", "Apple", "negative",
     "На iPhone от Apple пропадают уведомления, из-за этого пропускаю сообщения.",
     "На iPhone от Apple проподают уведомления, из-за этого пропускаю сообщения.",
     "На iPhone от Apple пропадают уведомления, из-за этого пропускаю сообщения!!! #сбой 📵",
     "С Apple iPhone снова лотерея: уведомления исчезают, важные сообщения мимо."),
    ("M02", "Samsung", "negative",
     "Телевизор Samsung зависает при переключении каналов, приходится перезагружать.",
     "Телевизор Samsung завесает при переключении каналов, приходится перезагружать.",
     "Телевизор Samsung зависает при переключении каналов, приходится перезагружать!!! #проблема",
     "Samsung TV решил медитировать при каждом переключении канала. Бесит."),
    ("M03", "Xiaomi", "negative",
     "После обновления приложения Xiaomi перестала работать кнопка управления лампой.",
     "После обновления приложения Xiaomi перестала работать кнопка управленя лампой.",
     "После обновления приложения Xiaomi перестала работать кнопка управления лампой. #сбой 😑",
     "Апдейт Xiaomi — и светом больше не управляю с телефона. Отличная идея, конечно."),
    ("M04", "Huawei", "negative",
     "Наушники Huawei постоянно разрывают соединение в метро, пользоваться неудобно.",
     "Наушники Huawei пастоянно разрывают соединение в метро, пользоваться неудобно.",
     "Наушники Huawei постоянно разрывают соединение в метро, пользоваться неудобно!!! #связь",
     "Huawei в метро превращает музыку в обрывки — наушники отваливаются каждые пять минут."),
    ("M05", "Apple", "negative",
     "Аккумулятор MacBook Apple стал разряжаться за пару часов, это раздражает.",
     "Аккумулятор MacBook Apple стал разряжаться за пару чесов, это раздражает.",
     "Аккумулятор MacBook Apple стал разряжаться за пару часов, это раздражает! #батарея",
     "Макбук Apple теперь просит розетку чаще, чем я кофе. Совсем не радует."),
    ("M06", "Samsung", "negative",
     "Поддержка Samsung неделю не отвечает на обращение по гарантии.",
     "Поддержка Samsung неделю не отвичает на обращение по гарантии.",
     "Поддержка Samsung неделю не отвечает на обращение по гарантии. #поддержка 😒",
     "С Samsung поддержкой играю в молчанку уже неделю, гарантийный вопрос висит."),
    ("M07", "Xiaomi", "negative",
     "Робот-пылесос Xiaomi пропускает половину комнаты и застревает под креслом.",
     "Робот-пылесос Xiaomi пропускает половину комнаты и застреваит под креслом.",
     "Робот-пылесос Xiaomi пропускает половину комнаты и застревает под креслом! #уборка",
     "От Xiaomi-пылесоса уборки ноль: то угол пропустит, то под стулом заснёт."),
    ("M08", "Huawei", "negative",
     "Планшет Huawei нагревается во время видеозвонка, держать его неприятно.",
     "Планшет Huawei нагреваеться во время видеозвонка, держать его неприятно.",
     "Планшет Huawei нагревается во время видеозвонка, держать его неприятно. #нагрев 🥵",
     "У Huawei планшет к концу созвона как грелка, в руках держать уже не хочется."),
]


def build_rows():
    rows = []
    for base_id, brand, label, *texts in CASES:
        for variant, message in zip(VARIANTS, texts):
            rows.append(dict(id=f"{base_id}_{variant}", base_id=base_id,
                             variant=variant, brand=brand, true_sentiment=label,
                             text=message, baseline_prediction="", qwen_prediction="",
                             qwen_elapsed_seconds="", qwen_error=""))
    return rows


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_csv_sha256(path: Path) -> str:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if not fields:
            raise ValueError(f"Нет заголовка: {path}")
        rows = list(reader)
    payload = [fields, [[row[field] for field in fields] for row in rows]]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_context(rows):
    """Сверить текущие файлы с паспортом, baseline и повторной оценкой test."""
    passport = json.loads((DOCS / 'dataset_passport.json').read_text(encoding='utf-8'))
    baseline = json.loads((DOCS / 'baseline_val_metrics.json').read_text(encoding='utf-8'))
    repeat = json.loads((DOCS / 'test_repeat_metrics.json').read_text(encoding='utf-8'))
    hashes = {kind: canonical_csv_sha256(DATA / f'{kind}.csv') for kind in ('train', 'val', 'test')}
    for kind, value in hashes.items():
        if passport['canonical_sha256'][f'{kind}.csv'] != value:
            raise ValueError(f'Датасет {kind} не совпадает с паспортом')
    if repeat['context']['data_sha256'] != hashes:
        raise ValueError('Повторная test-оценка относится к другим данным')
    if baseline['canonical_input_sha256'] != {'train': hashes['train'], 'validation': hashes['val']}:
        raise ValueError('Метрики baseline относятся к другим train/val')
    ctx = repeat['context']
    model_hash = file_sha256(MODEL)
    if baseline['model_sha256'] != model_hash or ctx['baseline_model_sha256'] != model_hash:
        raise ValueError('Baseline не совпадает с сохранёнными метриками')
    examples_hash = file_sha256(FROZEN_EXAMPLES)
    qwen_path = ROOT / 'app/ml/qwen_model.py'
    qwen_hash = file_sha256(qwen_path)
    if ctx['few_shot_examples_sha256'] != examples_hash or ctx['qwen_model_code_sha256'] != qwen_hash:
        raise ValueError('Код Qwen или few-shot примеры отличаются от повторной оценки')
    syntax = ast.parse(qwen_path.read_text(encoding='utf-8'))
    revisions = [node.value.value for node in syntax.body
                 if isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'MODEL_REVISION'
                 and isinstance(node.value, ast.Constant)]
    if len(revisions) != 1 or revisions[0] != ctx['qwen_revision']:
        raise ValueError('Ревизия Qwen отличается от повторной оценки')
    case_data = [(r['id'], r['brand'], r['text'], r['true_sentiment']) for r in rows]
    return {
        'dataset_canonical_sha256': hashes,
        'baseline_model_sha256': model_hash,
        'few_shot_examples_sha256': examples_hash,
        'qwen_model_code_sha256': qwen_hash,
        'qwen_model': ctx['qwen_model'], 'qwen_revision': ctx['qwen_revision'],
        'cases_sha256': hashlib.sha256(json.dumps(case_data, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest(),
        'script_sha256': file_sha256(Path(__file__).resolve()),
        'versions': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'scikit-learn', 'joblib')},
    }


def check_prerequisites():
    expected = {"negative": 8, "neutral": 8, "positive": 8}
    if len(CASES) != 24 or Counter(r[2] for r in CASES) != expected:
        raise ValueError("Состав стресс-набора: ожидалось 24 случая, по 8 на класс")
    if Counter(r[1] for r in CASES) != {x: 6 for x in ("Apple", "Samsung", "Xiaomi", "Huawei")}:
        raise ValueError("Ожидалось по 6 исходных случаев на бренд")
    ids = [r[0] for r in CASES]
    if len(set(ids)) != 24:
        raise ValueError("Повторные id")
    rows = build_rows()
    if len(rows) != 96 or len({r['text'].casefold().strip() for r in rows}) != 96:
        raise ValueError("Неправильное число записей или дубли текстов в стресс-наборе")
    for r in rows:
        if not r['text'].strip() or r['brand'].casefold() not in r['text'].casefold():
            raise ValueError(f"Отсутствует бренд/текст: {r['id']}")
    split_corpus = set()
    train_by_id = {}
    for kind in ("train", "val", "test"):
        path = DATA / f"{kind}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        split = read_csv(path)
        if len(split) != (840 if kind == 'train' else 180):
            raise ValueError(f"Неверное число сообщений в {path.name}")
        for r in split:
            split_corpus.add(r['text'].casefold().strip())
            if kind == "train":
                train_by_id[r['id']] = r
    overlaps = [r['id'] for r in rows if r['text'].casefold().strip() in split_corpus]
    if overlaps:
        raise ValueError(f"Есть полные совпадения с исходным датасетом: {overlaps}")
    if not MODEL.is_file():
        raise FileNotFoundError(f"Не найдена зафиксированная baseline: {MODEL}")
    if not FROZEN_EXAMPLES.is_file():
        raise FileNotFoundError(f"Не найдены фиксированные few-shot примеры: {FROZEN_EXAMPLES}")
    examples = json.loads(FROZEN_EXAMPLES.read_text(encoding='utf-8'))
    if not isinstance(examples, list) or tuple(e.get('id') for e in examples) != EXAMPLE_IDS:
        raise ValueError('Few-shot примеры отличаются от выбранных на validation')
    for e in examples:
        src = train_by_id.get(e['id'])
        if not src or any(e.get(k) != src.get(k) for k in ('brand', 'text', 'sentiment', 'group_id')):
            raise ValueError(f"Few-shot пример {e['id']} отличается от train")
    version = hashlib.sha256(json.dumps([(r['id'], r['text'], r['true_sentiment']) for r in rows],
                                      ensure_ascii=False).encode('utf-8')).hexdigest()[:16]
    context = verify_context(rows)
    print('=== ПРОВЕРКА STRESS-НАБОРА ===')
    print('Исходных сообщений: 24 (по 8 на класс; по 6 на бренд)')
    print('Вариантов на сообщение: 4; всего предсказаний для каждой модели: 96')
    print('Типы: clean / typos / noise / unusual')
    print(f'Точных совпадений с train/val/test: 0; версия набора: {version}')
    print('Baseline и Qwen сверены с метриками, закреплённой ревизией и примерами')
    print('Новые файлы current отделены от старых результатов; возобновление проверяет контекст')
    print('Train/val/test и итоговые метрики НЕ изменяются.')
    return rows, examples, version, context


def atomic_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(content, encoding='utf-8')
    os.replace(tmp, path)


def score(true, pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {
        'n':len(true), 'correct':sum(a == b for a,b in zip(true,pred)),
        'accuracy':round(float(accuracy_score(true, pred)), 6),
        'macro_precision':round(float(precision_score(true,pred,labels=LABELS,average='macro',zero_division=0)), 6),
        'macro_recall':round(float(recall_score(true,pred,labels=LABELS,average='macro',zero_division=0)), 6),
        'macro_f1':round(float(f1_score(true,pred,labels=LABELS,average='macro',zero_division=0)), 6),
    }


def report(rows, version):
    grouped = {}
    lines = [
        '# Дополнительный этап 1: устойчивость моделей к шуму и нетипичным входам', '',
        '**Исполнитель: ML-инженер.**', '',
        'Проверены 24 вручную составленных сообщения (8 на тональность, по 6 на бренд).',
        'Для каждого сообщения созданы четыре версии: обычная, с опечаткой, с шумом/хештегами и необычная формулировка.',
        'Все версии вручную составлены с сохранением предполагаемого смысла и эталонной метки.',
        'Всего 96 входов на каждую из двух зафиксированных моделей. Четыре версии одного случая образуют группу.',
        'Это отдельный стресс-тест, а не повторная оценка на `test.csv`.', '',
        '## Качество по типам входа', '',
        '| Тип | Модель | n | Accuracy | Macro Precision | Macro Recall | Macro F1 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for variant in VARIANTS:
        subset = [r for r in rows if r['variant'] == variant]
        for model, col in [('Baseline','baseline_prediction'),('Qwen Few-shot','qwen_prediction')]:
            m = score([r['true_sentiment'] for r in subset],[r[col] for r in subset])
            grouped[f'{variant}:{model}'] = m
            lines.append(f"| {variant} | {model} | {m['n']} | {m['accuracy']:.4f} | {m['macro_precision']:.4f} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} |")
    lines += ['', '## Парная устойчивость относительно обычного текста', '',
              '| Воздействие | Модель | Совпало предсказаний с clean | Смена правильного ответа на ошибку | Исправление ошибки clean |',
              '|---|---|---:|---:|---:|']
    by_base = {}
    for r in rows:
        by_base.setdefault(r['base_id'], {})[r['variant']] = r
    paired = {}
    for variant in VARIANTS[1:]:
        for label,col in [('Baseline','baseline_prediction'), ('Qwen Few-shot','qwen_prediction')]:
            compared = [(group['clean'],group[variant]) for group in by_base.values()]
            consistent = sum(a[col] == b[col] for a,b in compared)
            degrade = sum(a[col] == a['true_sentiment'] and b[col] != b['true_sentiment'] for a,b in compared)
            recovered = sum(a[col] != a['true_sentiment'] and b[col] == b['true_sentiment'] for a,b in compared)
            paired[f'{variant}:{label}'] = dict(consistent=consistent,degrade=degrade,recovered=recovered,n=len(compared))
            lines.append(f'| {variant} | {label} | {consistent}/24 | {degrade} | {recovered} |')
    lines += ['', '## Примеры изменения предсказания относительно clean', '',
              '| Случай | Воздействие | Бренд | Истинная метка | Модель | Было → Стало | Текст воздействия |',
              '|---|---|---|---|---|---|---|']
    changes = []
    for base_id, group in by_base.items():
        for variant in VARIANTS[1:]:
            for label,col in [('Baseline','baseline_prediction'),('Qwen Few-shot','qwen_prediction')]:
                original, changed = group['clean'], group[variant]
                if original[col] != changed[col]:
                    changes.append((base_id,variant,changed['brand'],changed['true_sentiment'],label,
                                    f'{original[col]} → {changed[col]}',changed['text']))
    for row in changes[:30]:
        lines.append('| ' + ' | '.join(str(x).replace('|','\\|').replace('\n',' ') for x in row) + ' |')
    if not changes:
        lines.append('| — | — | — | — | — | — | Предсказания не менялись |')
    lines += ['', '## Ограничения и правила интерпретации', '',
              '- 24 исходных случая — малый вручную составленный набор, не случайная выборка реальных социальных сетей.',
              '- Четыре версии одного сообщения зависимы: набор содержит 24 исходных случая, а не 96 независимых наблюдений.',
              '- Формулировки `unusual` вручную перефразированы и могут быть не идеально семантически эквивалентны оригиналу.',
              '- Опечатки и шум контролируемые; нельзя обобщать результат на все виды атак и ошибок ввода.',
              '- Промпты, модели, метки train/val/test и финальные тестовые метрики не изменялись.',
              '- Стресс-тест дополнительный; результаты не следует смешивать с единственной финальной оценкой на test.',
              '- После наблюдения результатов не подбирайте новые промпты/гиперпараметры по этому набору для подтверждения test.',
              '', f'Версия набора SHA256 (префикс): `{version}`.', '']
    write_text(REPORT_MD, '\n'.join(lines))
    return grouped, paired, changes


def run(rows, examples, version, context):
    # Записи ранее прерванного прогона допустимы только при совпадении контекста.
    if CONTEXT_JSON.exists():
        previous = json.loads(CONTEXT_JSON.read_text(encoding='utf-8'))
        if previous != context:
            raise ValueError('Контекст контрольной точки отличается; результаты не перезаписаны')
    elif any(path.exists() for path in (PRED_CSV, METRICS_JSON, REPORT_MD)):
        raise ValueError('Обнаружены результаты без контекста; файлы не перезаписаны')
    else:
        write_text(CONTEXT_JSON, json.dumps(context, ensure_ascii=False, indent=2) + '\n')
    # Load only the previously frozen and trusted project model.
    import joblib
    from sklearn.pipeline import Pipeline
    pipeline = joblib.load(MODEL)
    if not isinstance(pipeline, Pipeline) or 'tfidf' not in pipeline.named_steps:
        raise ValueError('Неожиданное содержимое файла сохранённой baseline')
    bp = pipeline.predict([r['text'] for r in rows]).tolist()
    for r,p in zip(rows,bp):
        if p not in LABELS:
            raise ValueError(f'Baseline вернула неизвестную метку {p!r}')
        r['baseline_prediction'] = p
    if PRED_CSV.exists():
        saved = read_csv(PRED_CSV)
        if len(saved) != len(rows):
            raise ValueError('Старый checkpoint имеет другую длину; не перезаписываем')
        for curr, old in zip(rows,saved):
            for key in ('id','base_id','variant','brand','true_sentiment','text'):
                if curr[key] != old.get(key):
                    raise ValueError(f'Checkpoint не соответствует сценарию {curr["id"]}; остановка')
            curr['qwen_prediction'] = old.get('qwen_prediction','')
            curr['qwen_elapsed_seconds'] = old.get('qwen_elapsed_seconds','')
            curr['qwen_error'] = old.get('qwen_error','')
    pending = sum(r['qwen_prediction'] not in LABELS for r in rows)
    print(f'Baseline: 96 предсказаний готовы. Qwen: осталось {pending}/96.')
    if pending:
        sys.path.insert(0,str(ROOT))
        import app.ml.qwen_model as qwen_module
        qwen_module.EXAMPLES = [(e['brand'],e['text'],e['sentiment']) for e in examples]
        model = qwen_module.QwenClassifier()
        for idx,r in enumerate(rows,1):
            if r['qwen_prediction'] in LABELS:
                continue
            start = time.monotonic()
            try:
                prediction = model.predict(r['text'],r['brand'],'few-shot')
                if prediction not in LABELS:
                    raise ValueError(f'Неизвестная метка Qwen {prediction!r}')
                r['qwen_prediction'] = prediction
                r['qwen_error'] = ''
            except Exception as exc:
                r['qwen_prediction'] = ''
                r['qwen_error'] = f'{type(exc).__name__}: {exc}'[:350]
            r['qwen_elapsed_seconds'] = f'{time.monotonic()-start:.2f}'
            atomic_csv(PRED_CSV,rows)
            print(f'[{idx:02d}/96] {r["id"]}: {r["qwen_prediction"] or "ERROR"} (эталон {r["true_sentiment"]})',flush=True)
    incomplete = [r['id'] for r in rows if r['qwen_prediction'] not in LABELS]
    if incomplete:
        print(f'Незавершённых ответов: {len(incomplete)}. Повтори --run, успешные будут пропущены.')
        raise SystemExit(2)
    from sklearn.metrics import accuracy_score
    grouped,paired,changes = report(rows,version)
    metrics = {
        'description':'Дополнительный стресс-тест. Без изменений train/val/test и моделей.',
        'experiment':'noise_robustness_current', 'context':context, 'set_hash_sha256_prefix':version,
        'base_cases':24,'variants_per_case':4,'evaluations_per_model':len(rows),
        'grouped_metrics':grouped,'paired_consistency':paired,
        'changed_prediction_cases':len(changes),
        'qwen_inference_seconds_total':round(sum(float(r['qwen_elapsed_seconds'] or 0) for r in rows),2),
        'created_utc':datetime.now(timezone.utc).isoformat(),
    }
    DOCS.mkdir(parents=True,exist_ok=True)
    write_text(METRICS_JSON,json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
    print('\n=== УСТОЙЧИВОСТЬ К ШУМУ: ДОПОЛНИТЕЛЬНЫЙ ЭКСПЕРИМЕНТ ===')
    for variant in VARIANTS:
        print(f'{variant:9} | Baseline F1={grouped[f"{variant}:Baseline"]["macro_f1"]:.4f} '
              f'| Qwen Few-shot F1={grouped[f"{variant}:Qwen Few-shot"]["macro_f1"]:.4f}')
    print(f'Парных смен предсказаний относительно clean: {len(changes)}')
    print(f'Отчёт: {REPORT_MD.relative_to(ROOT)}')
    print(f'Метрики: {METRICS_JSON.relative_to(ROOT)}')
    print(f'Предсказания: {PRED_CSV.relative_to(ROOT)}')
    print(f'Контекст: {CONTEXT_JSON.relative_to(ROOT)}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='Проверить набор без запуска модели')
    mode.add_argument('--run',action='store_true',help='Запустить стресс-тест на 96 входах')
    args=p.parse_args()
    rows,examples,version,context=check_prerequisites()
    if args.check:
        print('Проверка пройдена. Модели не запускались.')
        return
    run(rows,examples,version,context)

if __name__ == '__main__':
    main()
