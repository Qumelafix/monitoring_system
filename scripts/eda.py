#!/usr/bin/env python3
"""Проверка итогового набора, журналов ручной проверки и генерация EDA."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
DOCS = ROOT / 'docs'
FIGURES = DOCS / 'figures'
REVIEW_LOG = DOCS / 'data_review_log.csv'
FULL = DATA / 'brand_sentiment.csv'
SPLITS = ('train', 'val', 'test')
BRANDS = ('Apple', 'Samsung', 'Xiaomi', 'Huawei')
LABELS = ('negative', 'neutral', 'positive')
REQUIRED = {'id', 'created_at', 'source', 'brand', 'text', 'sentiment', 'group_id', 'scenario_type', 'variant_index', 'review_status', 'review_method', 'split', 'original_sentiment', 'text_was_corrected', 'label_was_corrected'}
AUDIT_FIELDS = {'id', 'split', 'brand', 'confirmed_sentiment', 'label_changed', 'text_changed', 'review_type', 'reviewed_by_role', 'historical_review_method'}
TARGETS = [DOCS / 'dataset_passport.json', DOCS / 'eda_report.md', DOCS / 'eda_stats.json', FIGURES / 'dataset_sentiment.png', FIGURES / 'dataset_brand_sentiment.png', FIGURES / 'dataset_text_lengths.png']


def load(path, required):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not required.issubset(fields):
            raise ValueError(f'Некорректные столбцы {path}: отсутствуют {sorted(required-set(fields))}')
        rows = list(reader)
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError(f'Пустой или некорректный CSV: {path}')
    if any(not r['id'].strip() for r in rows) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Пустой или повторяющийся ID: {path}')
    return fields, rows


def canonical_sha256(fields, rows):
    """UTF-8 JSON-массив заголовка и строк в исходном порядке; не зависит от CRLF/BOM."""
    canonical = [fields, [[row[field] for field in fields] for row in rows]]
    payload = json.dumps(canonical, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def quantile(values, q):
    values = sorted(values)
    pos = (len(values)-1)*q
    lo, hi = int(pos), min(int(pos)+1, len(values)-1)
    return round(values[lo] + (pos-lo)*(values[hi]-values[lo]), 1)


def table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines.extend('| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows)
    return '\n'.join(lines)


def charts(rows):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    FIGURES.mkdir(parents=True, exist_ok=True)
    counts = Counter(r['sentiment'] for r in rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(LABELS, [counts[x] for x in LABELS]); ax.bar_label(bars)
    ax.set_ylabel('Сообщений'); ax.set_title('Распределение тональности'); fig.tight_layout()
    fig.savefig(TARGETS[3], dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = list(range(len(BRANDS))); width = 0.24
    for i, label in enumerate(LABELS):
        vals = [sum(r['brand'] == b and r['sentiment'] == label for r in rows) for b in BRANDS]
        ax.bar([x + (i-1)*width for x in xs], vals, width, label=label)
    ax.set_xticks(xs, BRANDS); ax.set_ylabel('Сообщений'); ax.set_title('Тональность по брендам'); ax.legend(); fig.tight_layout()
    fig.savefig(TARGETS[4], dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist([len(r['text']) for r in rows], bins=28)
    ax.set_xlabel('Длина сообщения, символов'); ax.set_ylabel('Частота'); ax.set_title('Длина сообщений'); fig.tight_layout()
    fig.savefig(TARGETS[5], dpi=150); plt.close(fig)
    return [str(p.relative_to(ROOT)) for p in TARGETS[3:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Разрешить перезапись файлов результатов EDA')
    args = parser.parse_args()
    existing = [str(p.relative_to(ROOT)) for p in TARGETS if p.exists()]
    if existing and not args.force:
        raise ValueError(f'Файлы результата уже существуют: {existing}; используйте --force после проверки')
    fields, rows = load(FULL, REQUIRED)
    if len(rows) != 1200:
        raise ValueError(f'Ожидалось 1200 сообщений, найдено {len(rows)}')
    by_id = {r['id']: r for r in rows}
    per_group = defaultdict(list)
    seen_text = {}
    loose_text = {}
    loose_pairs = []
    no_brand = []
    for r in rows:
        rid = r['id']
        for field in ('id', 'created_at', 'source', 'brand', 'text', 'sentiment', 'group_id', 'split'):
            if not r[field].strip():
                raise ValueError(f'Пустое поле {field}: {rid}')
        if r['sentiment'] not in LABELS or r['brand'] not in BRANDS or r['split'] not in SPLITS:
            raise ValueError(f'Неизвестный класс, бренд или выборка: {rid}')
        if r['original_sentiment'] not in LABELS or r['text_was_corrected'] not in {'0', '1'} or r['label_was_corrected'] not in {'0', '1'}:
            raise ValueError(f'Некорректные исторические отметки: {rid}')
        if r['review_method'] not in {'human_reviewed_seed', 'human_reviewed_variant', 'automatic_screening_only'}:
            raise ValueError(f'Неизвестный исторический метод проверки: {rid}')
        if not re.fullmatch(r'scenario_\d{3}', r['group_id']):
            raise ValueError(f'Некорректная группа: {rid}')
        datetime.fromisoformat(r['created_at'])
        per_group[r['group_id']].append(r)
        normalized = ' '.join(r['text'].casefold().split())
        if normalized in seen_text:
            raise ValueError(f'Повторяющиеся тексты: {seen_text[normalized]}, {rid}')
        seen_text[normalized] = rid
        loose = ''.join(c for c in r['text'].casefold() if c.isalnum())
        if loose in loose_text:
            loose_pairs.append([loose_text[loose], rid])
        else:
            loose_text[loose] = rid
        if not re.search(r'(?<!\w)' + re.escape(r['brand']) + r'(?!\w)', r['text'], re.I):
            no_brand.append(rid)
    if len(per_group) != 240:
        raise ValueError('Ожидалось 240 групп')
    for group, items in per_group.items():
        if (len(items) != 5 or {r['variant_index'] for r in items} != {'0','1','2','3','4'}
                or len({r['brand'] for r in items}) != 1 or len({r['split'] for r in items}) != 1):
            raise ValueError(f'Некорректная группа {group}')
    datasets = {}
    split_fields = {}
    assigned = set()
    split_sizes = {'train':840, 'val':180, 'test':180}
    split_groups = {'train':168, 'val':36, 'test':36}
    for split in SPLITS:
        f, subset = load(DATA / f'{split}.csv', REQUIRED)
        if f != fields or len(subset) != split_sizes[split]:
            raise ValueError(f'Некорректный заголовок или размер {split}')
        if len({r['group_id'] for r in subset}) != split_groups[split]:
            raise ValueError(f'Неверное количество групп {split}')
        for r in subset:
            if r['id'] in assigned or by_id.get(r['id']) != r or r['split'] != split:
                raise ValueError(f'Несоответствие выборки {split}: {r["id"]}')
            assigned.add(r['id'])
        datasets[split] = subset
        split_fields[split] = f
    if assigned != set(by_id):
        raise ValueError('Выборки не покрывают общий набор')
    audit_fields, audit = load(REVIEW_LOG, AUDIT_FIELDS)
    automatic_ids = {r['id'] for r in rows if r['review_method'] == 'automatic_screening_only'}
    if len(audit) != 579 or {r['id'] for r in audit} != automatic_ids:
        raise ValueError('Журнал не соответствует 579 записям исторического автоскрининга')
    for a in audit:
        r = by_id[a['id']]
        if (a['split'] != r['split'] or a['brand'] != r['brand']
                or a['confirmed_sentiment'] != r['sentiment']
                or a['review_type'] != 'manual_confirmation_original_label_visible'
                or a['historical_review_method'] != 'automatic_screening_only'
                or not a['reviewed_by_role'].strip()
                or a['label_changed'] not in {'0','1'} or a['text_changed'] not in {'0','1'}):
            raise ValueError(f'Несоответствие журнала: {a["id"]}')
    counts = Counter(r['review_method'] for r in rows)
    if counts != {'human_reviewed_seed':240, 'human_reviewed_variant':381, 'automatic_screening_only':579}:
        raise ValueError(f'Неожиданная история проверок: {dict(counts)}')
    if any(a['label_changed'] != '0' for a in audit):
        raise ValueError('В журнале обнаружено изменение метки; проверьте происхождение данных')
    sentiments = {x: sum(r['sentiment'] == x for r in rows) for x in LABELS}
    brand_sentiment = {b: {lab: sum(r['brand'] == b and r['sentiment'] == lab for r in rows) for lab in LABELS} for b in BRANDS}
    audit_text_ids = {a['id'] for a in audit if a['text_changed'] == '1'}
    historical_text_ids = {r['id'] for r in rows if r['text_was_corrected'] == '1'}
    final_correction_ids = historical_text_ids | audit_text_ids
    lengths = [len(r['text']) for r in rows]
    words = [len(r['text'].split()) for r in rows]
    distribution = lambda values: dict(sorted(Counter(values).items()))
    split_details = {k: {'rows': len(v), 'groups': len({r['group_id'] for r in v}), 'sentiment_distribution': distribution(r['sentiment'] for r in v)} for k,v in datasets.items()}
    stats = {'rows':len(rows), 'groups':len(per_group), 'sentiment_distribution':sentiments,
             'brand_sentiment_distribution':brand_sentiment,
             'source_distribution':distribution(r['source'] for r in rows),
             'historical_review_method_distribution':dict(counts),
             'human_review_confirmed_via_log':len(audit), 'total_human_reviewed':621+len(audit),
             'audit_visible_original_labels':True, 'audit_changed_labels':sum(a['label_changed']=='1' for a in audit),
             'audit_text_corrected_ids':sorted(audit_text_ids),
             'unique_texts_corrected_across_recorded_reviews':len(final_correction_ids),
             'initial_label_corrections':sum(r['label_was_corrected']=='1' for r in rows),
             'missing_required_values':0, 'exact_normalized_duplicates':0,
             'punctuation_insensitive_duplicate_pairs':loose_pairs, 'without_literal_brand':no_brand,
             'text_length_chars':{'min':min(lengths),'max':max(lengths),'mean':round(mean(lengths),1),'median':round(median(lengths),1),'p05':quantile(lengths,.05),'p95':quantile(lengths,.95)},
             'text_length_words':{'min':min(words),'max':max(words),'mean':round(mean(words),1),'median':round(median(words),1)},
             'splits':split_details, 'group_overlap':False, 'synthetic':True}
    canonical = {'brand_sentiment.csv':canonical_sha256(fields,rows), 'data_review_log.csv':canonical_sha256(audit_fields,audit)}
    canonical.update({f'{s}.csv':canonical_sha256(split_fields[s],datasets[s]) for s in SPLITS})
    passport = {'dataset_name':'Синтетические русскоязычные сообщения о брендах',
                'purpose':'Классификация тональности к выбранному бренду',
                'synthetic_data':True,'records':len(rows),'groups':len(per_group),
                'sentiment_distribution':sentiments, 'brand_sentiment_distribution':brand_sentiment,
                'splits':split_details, 'human_reviewed':621+len(audit),
                'review_history':{'initial_human_reviewed':621,'subsequent_manual_confirmation':len(audit),
                                  'subsequent_original_labels_visible':True,'additional_text_correction_ids':sorted(audit_text_ids),
                                  'additional_label_changes':sum(a['label_changed']=='1' for a in audit),
                                  'historical_review_method_preserved':True,'log':'docs/data_review_log.csv'},
                'canonical_sha256':canonical,
                'canonical_hash_method':'SHA-256 UTF-8 JSON без пробелов: [список заголовков, массив строк в порядке CSV]; значения являются строками, ensure_ascii=False. BOM и переносы строк CSV не влияют.',
                'limitations':['Данные синтетические и не являются репрезентативной выборкой реальных публикаций.',
                               'При последующем подтверждении 579 сообщений исходные метки были видны проверяющему; слепая и межэкспертная проверка не проводились.',
                               'Историческое поле review_method сохранено; подтверждения записаны в отдельном журнале.',
                               'Семантическое сходство разных сценариев полностью не исключено.',
                               'Тестовая выборка уже использовалась и её ошибки изучались; повторная оценка не является новой независимой проверкой.']}
    graph_paths = charts(rows)
    stats['charts'] = graph_paths
    by_split_rows = [[s, split_details[s]['rows'], split_details[s]['groups']] + [split_details[s]['sentiment_distribution'].get(l,0) for l in LABELS] for s in SPLITS]
    lines = ['# Разведочный анализ набора данных', '',
             '## Источник и проверка', '',
             'Набор содержит синтетические русскоязычные сообщения. Источники и даты смоделированы; это не собранные публикации пользователей.',
             f'Всего {len(rows)} сообщений и {len(per_group)} групп сценариев. По пять вариантов каждого сценария находятся в одной выборке.',
             f'По историческим отметкам вручную проверено 621 сообщение. Для остальных {len(audit)} журнал содержит последующее ручное подтверждение с видимыми исходными метками. Итого ручная проверка охватывает {621+len(audit)} сообщений.',
             f'В дополнительной проверке исправлены тексты: {", ".join(sorted(audit_text_ids))}; меток изменено: {sum(a["label_changed"]=="1" for a in audit)}. Исторический review_method сохраняет исходный этап и не отражает последующее подтверждение.', '',
             '## Объём и целостность', '',
             table(['Показатель','Значение'],[['Сообщений',len(rows)],['Групп',len(per_group)],['Пустых обязательных полей',0],['Повторов после нормализации регистра и пробелов',0],['Пар совпадений без пунктуации',len(loose_pairs)],['Без буквального упоминания бренда',len(no_brand)],['Разных текстов с зарегистрированными исправлениями',len(final_correction_ids)],['Метки с зарегистрированными исправлениями',sum(r['label_was_corrected']=='1' for r in rows)]]), '',
             'ID без буквального упоминания бренда: ' + (', '.join(no_brand) if no_brand else 'нет') + '.',
             'Совпадения без буквального бренда требуют контекстной интерпретации.', '',
             '## Распределение классов и брендов', '',
             table(['Бренд'] + list(LABELS) + ['Всего'],[[b]+[brand_sentiment[b][l] for l in LABELS]+[sum(brand_sentiment[b].values())] for b in BRANDS]), '',
             table(['Метка','Количество','Доля, %'],[[l,sentiments[l],round(100*sentiments[l]/len(rows),2)] for l in LABELS]), '',
             '## Разделение', '',
             table(['Выборка','Сообщений','Групп']+list(LABELS),by_split_rows), '',
             'Совпадений ID и групп между выборками нет. Тестовая выборка уже использовалась и её ошибки изучались; повторная оценка не является новой независимой проверкой.', '',
             '## Длина текстов', '',
             table(['Показатель','Символов','Слов по пробелам'],[['Минимум',min(lengths),min(words)],['Среднее',round(mean(lengths),1),round(mean(words),1)],['Медиана',round(median(lengths),1),round(median(words),1)],['Максимум',max(lengths),max(words)]]), '',
             '## Синтетические источники', '',table(['Источник','Сообщений'],list(distribution(r['source'] for r in rows).items())), '',
             '## Ограничения', '',
             '- Сообщения синтетические и не представляют случайную выборку реальных социальных сетей.',
             '- При последующем подтверждении 579 сообщений предложенные метки были видны проверяющему.',
             '- Смысловая близость текстов из разных групп не исключена.',
             '- Структурные проверки не доказывают правильность каждой метки.', '',
             '## Графики', '']
    if graph_paths:
        lines += [f'![{Path(p).stem}]({Path(p).relative_to("docs").as_posix()})' for p in graph_paths]
    else:
        lines += ['Графики не построены: пакет matplotlib не установлен.']
    DOCS.mkdir(parents=True, exist_ok=True)
    TARGETS[0].write_text(json.dumps(passport, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    TARGETS[1].write_text('\n'.join(lines)+'\n',encoding='utf-8')
    TARGETS[2].write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    print('=== ПРОВЕРКА И EDA ВЫПОЛНЕНЫ ===')
    print(f'Сообщений: {len(rows)}; групп: {len(per_group)}; классы: {sentiments}')
    print('Train / val / test:', '/'.join(str(len(datasets[s])) for s in SPLITS))
    print(f'Историческая ручная проверка: 621; последующая: {len(audit)}; всего: {621+len(audit)}')
    print('Дополнительные исправления текста:', ', '.join(sorted(audit_text_ids)))
    print('Пары совпадений без учёта пунктуации:', len(loose_pairs))
    print('Сохранены:', ', '.join(str(p.relative_to(ROOT)) for p in TARGETS[:3]))
    print('Графики:', ', '.join(graph_paths) if graph_paths else 'matplotlib не установлен')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'Ошибка: {exc}') from exc
