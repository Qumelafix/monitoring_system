"""Create a *draft* of synthetic Russian brand reviews via local Ollama.

Input:  240 approved scenarios from data/raw/scenario_catalog.csv
Output: data/raw/synthetic_brand_reviews_draft_v2.csv (5 rows per scenario)

Run a 4-scenario pilot: python3 scripts/generate_1200_draft.py --limit 4
Resume to full draft:   python3 scripts/generate_1200_draft.py --all

Checks explicit target brand, duplicates and input format; human/semantic review is still required.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

CATALOG = Path('data/raw/scenario_catalog.csv')
OUTPUT = Path('data/raw/synthetic_brand_reviews_draft_v2.csv')
MODEL = 'gemma3:4b'  # NOT Qwen: Qwen is the evaluated model in the coursework
OLLAMA_URL = 'http://127.0.0.1:11434'
RANDOM_SEED = 42
SOURCE_NAMES = ('Telegram', 'VK', 'X', 'Pikabu', 'YouTube')
BRANDS = ('Apple', 'Samsung', 'Xiaomi', 'Huawei')
LABELS = ('positive', 'neutral', 'negative')
COLUMNS = (
    'id', 'created_at', 'source', 'brand', 'text', 'sentiment',
    'group_id', 'scenario_type', 'variant_index', 'review_status',
    'generation_model'
)
SCHEMA = {
    'type': 'object',
    'properties': {
        'variants': {
            'type': 'array',
            'items': {'type': 'string'},
            'minItems': 4,
            'maxItems': 4,
        }
    },
    'required': ['variants'],
    'additionalProperties': False,
}


def normalize(text):
    """Normalize whitespace and punctuation for *basic* duplicate detection."""
    return re.sub(r'[^\w]+', ' ', text.casefold(), flags=re.UNICODE).strip()


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_scenarios():
    if not CATALOG.is_file():
        raise ValueError(f'Не найден каталог: {CATALOG}')
    rows = read_csv(CATALOG)
    if len(rows) != 240:
        raise ValueError(f'В каталоге должно быть 240 сценариев, сейчас {len(rows)}')
    ids = set()
    counts = Counter()
    for row in rows:
        scenario_id = row['scenario_id'].strip()
        if scenario_id in ids:
            raise ValueError(f'Повторный scenario_id: {scenario_id}')
        ids.add(scenario_id)
        if row['review_status'] != 'approved':
            raise ValueError(f'Сценарий {scenario_id} ещё не одобрен')
        if row['brand'] not in BRANDS or row['sentiment'] not in LABELS:
            raise ValueError(f'Неверный бренд/класс в {scenario_id}')
        if not row['base_text'].strip():
            raise ValueError(f'Пустой текст в {scenario_id}')
        counts[row['brand'], row['sentiment']] += 1
    if any(counts[b, s] != 20 for b in BRANDS for s in LABELS):
        raise ValueError('Нарушен баланс каталога: нужно по 20 сценариев на бренд/класс')
    return rows


def existing_draft(scenarios):
    if not OUTPUT.exists():
        return [], set(), set()
    rows = read_csv(OUTPUT)
    groups = Counter(row['group_id'] for row in rows)
    known = {row['scenario_id']: row for row in scenarios}
    seen = set()
    for group_id, count in groups.items():
        if count != 5 or group_id not in known:
            raise ValueError(
                f'Некорректная группа в существующем черновике: {group_id} ({count} строк). '
                'Ничего не перезаписываем.'
            )
    variants = {}
    for row in rows:
        g = row['group_id']
        if row['brand'] != known[g]['brand'] or row['sentiment'] != known[g]['sentiment']:
            raise ValueError(f'Не совпадает бренд/метка группы {g}')
        variants.setdefault(g, set()).add(row['variant_index'])
        key = normalize(row['text'])
        if not key or key in seen:
            raise ValueError(f'Повтор текста в существующем черновике: {g}')
        seen.add(key)
    if any(values != {'0', '1', '2', '3', '4'} for values in variants.values()):
        raise ValueError('Неверные номера вариантов в существующем черновике')
    return rows, set(groups), seen


def check_ollama():
    try:
        with urllib.request.urlopen(OLLAMA_URL + '/api/tags', timeout=7) as resp:
            data = json.load(resp)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            'Нет подключения к локальному Ollama. Откройте Ollama на Mac; '
            'проверьте командой: ollama list'
        ) from exc
    found = {x.get('name') for x in data.get('models', [])}
    if MODEL not in found:
        raise RuntimeError(
            f'Модель {MODEL} ещё не загружена. Выполните: ollama pull {MODEL}'
        )


def contains_brand(text, brand):
    """Find an explicit target brand mention (case-insensitive, word-bounded)."""
    return re.search(
        rf'(?<!\w){re.escape(brand)}(?!\w)', text,
        flags=re.IGNORECASE | re.UNICODE,
    ) is not None


def request_paraphrases(row, attempt, feedback=''):
    """Ask Gemma to paraphrase without changing the scenario or sentiment."""
    brand = row['brand']
    label = row['sentiment']
    source = row['base_text']
    kind = row.get('scenario_type', 'base')
    prompt = (
        'ЗАДАНИЕ: Создай ровно ЧЕТЫРЕ самостоятельных, естественных русскоязычных '
        'поста/комментария на основе заданного исходного сообщения. '
        'Это СИНТЕТИЧЕСКИЕ примеры, не цитаты реальных людей.\n'
        f'Целевой бренд: {brand}.\n'
        f'Эталонная тональность: {label}.\n'
        f'Тип исходного сценария: {kind}.\n\n'
        'ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА (применяются к КАЖДОМУ из 4 вариантов):\n'
        f'1. Явно упомяни бренд ровно как {brand} (латинскими буквами) '
        'хотя бы один раз в каждом сообщении. Не заменяй бренд местоимением, '
        'словом «они» или моделью устройства.\n'
        '2. Сохрани ключевую ситуацию: то же устройство или тип продукта, '
        'ту же проблему/преимущество/вопрос и отношение автора. '
        'Если речь об обновлении и вылетах приложений, не заменяй это '
        'медленным устройством, перегревом или плохим сервисом.\n'
        '3. Сохрани исходную тональность именно по отношению к указанному '
        'бренду: positive — итоговая похвала, negative — итоговая критика, '
        'neutral — фактическое сообщение или вопрос БЕЗ субъективной оценки.\n'
        '4. Если исходник ироничный/саркастичный, сохрани иронию и '
        'отрицательную оценку. Если впечатление смешанное, сохрани обе стороны '
        'и первоначальную итоговую оценку. Если исходник — вопрос, оставь '
        'вопрос; не выдумывай ответ или информацию о продукте.\n'
        '5. Не придумывай новые технические характеристики, факты, '
        'даты, события, места, жалобы или неподтверждённые подробности. '
        'Не добавляй других брендов, если их нет в исходнике.\n'
        '6. Варианты должны естественно отличаться: порядок фраз, длина, '
        'интонация и стиль. Избегай штампов («просто космос», «полный отстой» '
        'в каждом отзыве), странных метафор, канцелярита, чрезмерной '
        'театральности, случайной грубости и однообразных восклицаний. '
        'Не меняй простую идею на совершенно другой рассказ.\n'
        '7. Пиши от лица обычных пользователей соцсетей. '
        'Каждый вариант — один компактный комментарий, 1–3 предложения; '
        'длина 35–300 символов. Можно немного разговорности/эмодзи, '
        'если это естественно. Не повторяй дословно исходник.\n'
        '8. Не используй слова positive/neutral/negative в тексте комментария. '
        'Не добавляй нумерацию, комментарии редактора или пояснения.\n\n'
        f'ИСХОДНОЕ СООБЩЕНИЕ: {source}\n\n'
        'Верни только JSON-объект с единственным полем variants — '
        'массивом ровно из 4 строк.'
    )
    if feedback:
        prompt += (
            '\n\nПРЕДЫДУЩИЙ ОТВЕТ НЕ ПРОШЁЛ АВТОПРОВЕРКУ. '
            f'Причина: {feedback}. Исправь её во всех четырёх вариантах.'
        )
    body = {
        'model': MODEL,
        'messages': [
            {
                'role': 'system',
                'content': (
                    'Ты внимательный редактор русскоязычных синтетических '
                    'сообщений. Точно сохраняй смысл, целевой бренд и тональность. '
                    'Отвечай только валидным JSON.'
                ),
            },
            {'role': 'user', 'content': prompt},
        ],
        'stream': False,
        'format': SCHEMA,
        'options': {
            'temperature': 0.65,
            'top_p': 0.9,
            'num_predict': 800,
            'seed': RANDOM_SEED + attempt,
        },
    }
    data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(
        OLLAMA_URL + '/api/chat', data=data,
        headers={'Content-Type': 'application/json'}, method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            output = json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')[:400]
        raise RuntimeError(f'Ошибка Ollama HTTP {exc.code}: {detail}') from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'Ошибка обращения к Ollama: {exc}') from exc
    try:
        result = json.loads(output['message']['content'])
        variants = result['variants']
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError('Ответ модели не соответствует формату JSON variants') from exc
    if not isinstance(variants, list) or len(variants) != 4:
        raise ValueError('Модель должна вернуть ровно четыре варианта')
    if any(not isinstance(v, str) or not 30 <= len(v.strip()) <= 350 for v in variants):
        raise ValueError('Пустой, слишком короткий или слишком длинный вариант')
    return [x.strip().replace('\n', ' ') for x in variants]


def validate_variants(scenario, variants, seen):
    """Deterministic checks. Semantic label correctness still needs human review."""
    brand = scenario['brand']
    source = scenario['base_text']
    reference = [normalize(source), *map(normalize, variants)]
    if len(set(reference)) != 5:
        return 'Варианты совпадают с оригиналом или друг с другом'
    if any(v in seen for v in reference):
        return 'Есть точный нормализованный повтор ранее сохранённого текста'

    for number, variant in enumerate(variants, 1):
        if not contains_brand(variant, brand):
            return f'Вариант {number}: нет явного упоминания бренда {brand}'
        for other_brand in BRANDS:
            if other_brand == brand:
                continue
            if contains_brand(variant, other_brand) and not contains_brand(source, other_brand):
                return f'Вариант {number}: добавлен посторонний бренд {other_brand}'

    for i, first in enumerate(reference):
        for second in reference[i + 1:]:
            if SequenceMatcher(None, first, second).ratio() > 0.91:
                return 'Слишком похожие тексты внутри одного сценария'
    return None


def make_rows(scenario, variants):
    rng_seed = int.from_bytes(
        hashlib.sha256((scenario['scenario_id'] + str(RANDOM_SEED)).encode()).digest()[:8],
        'big',
    )
    rng = random.Random(rng_seed)
    start_date = datetime(2026, 9, 1)
    result = []
    for index, text in enumerate([scenario['base_text'], *variants]):
        day = rng.randint(0, 60)
        minute = rng.randint(0, 1439)
        fake_date = start_date + timedelta(days=day, minutes=minute)
        result.append({
            'id': scenario['scenario_id'].replace('scenario_', 'S') + f'_V{index}',
            'created_at': fake_date.strftime('%Y-%m-%d %H:%M:%S'),
            'source': rng.choice(SOURCE_NAMES),
            'brand': scenario['brand'],
            'text': text,
            'sentiment': scenario['sentiment'],
            'group_id': scenario['scenario_id'],
            'scenario_type': scenario['scenario_type'],
            'variant_index': index,
            'review_status': 'approved' if index == 0 else 'pending',
            'generation_model': 'reviewed_seed' if index == 0 else MODEL,
        })
    return result


def atomic_write(rows):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp_path = OUTPUT.with_suffix('.tmp')
    with temp_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp_path, OUTPUT)


def main():
    parser = argparse.ArgumentParser(description='Генерация черновика синтетического датасета')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--limit', type=int, default=4, help='Количество НОВЫХ сценариев за запуск (по умолчанию 4)')
    mode.add_argument('--all', action='store_true', help='Продолжить до всех 240 сценариев')
    args = parser.parse_args()
    if not args.all and args.limit < 1:
        parser.error('--limit должен быть положительным')
    scenarios = load_scenarios()
    records, complete_groups, seen = existing_draft(scenarios)
    pending = [s for s in scenarios if s['scenario_id'] not in complete_groups]
    if not pending:
        print(f'Черновик уже содержит {len(records)} записей: {OUTPUT}')
        return
    if not args.all and not complete_groups and args.limit == 4:
        # Содержательный пилот: разные бренды и классы,
        # включая сарказм и информационное сообщение.
        pilot_ids = ('scenario_008', 'scenario_014', 'scenario_019', 'scenario_034')
        by_id = {row['scenario_id']: row for row in pending}
        pending = [by_id[sid] for sid in pilot_ids]
    else:
        pending = pending if args.all else pending[:args.limit]
    check_ollama()
    print(f'Модель генерации: {MODEL} (отдельно от основной Qwen)')
    print(f'Уже готово групп: {len(complete_groups)}; сейчас генерируем: {len(pending)}', flush=True)
    for step, scenario in enumerate(pending, start=1):
        error = None
        for attempt in range(1, 4):
            try:
                variants = request_paraphrases(scenario, attempt, feedback=error or '')
                error = validate_variants(scenario, variants, seen)
                if error is None:
                    break
                print(f'  {scenario["scenario_id"]}: попытка {attempt}, замечание: {error}', flush=True)
            except (ValueError, RuntimeError) as exc:
                error = str(exc)
                print(f'  {scenario["scenario_id"]}: попытка {attempt}, ошибка: {error}', flush=True)
        if error is not None:
            raise RuntimeError(
                f'Не удалось качественно сгенерировать {scenario["scenario_id"]} '
                f'после трёх попыток: {error}. Уже созданные строки сохранены.'
            )
        new_rows = make_rows(scenario, variants)
        records.extend(new_rows)
        seen.update(normalize(r['text']) for r in new_rows)
        atomic_write(records)
        print(f'{step}/{len(pending)}: {scenario["scenario_id"]} — 5 текстов, сохранено {len(records)}', flush=True)
    print('\nГенерация текущей партии завершена.')
    print(f'Файл: {OUTPUT}')
    print(f'Всего записей: {len(records)} / 1200')
    print(f'Не проверенные человеком варианты: {sum(r["review_status"] == "pending" for r in records)}')
    print('ВНИМАНИЕ: это ЧЕРНОВИК, а не итоговый датасет; нужна проверка смысловых меток и близких текстов.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print('ОШИБКА:', exc, file=sys.stderr)
        sys.exit(1)
