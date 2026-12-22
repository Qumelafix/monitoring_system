#!/usr/bin/env python3
"""Сводка сохранённых исследований; обучение и инференс не выполняются."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
DATA = ROOT / 'data' / 'processed'
SOURCES = {
    'lr': DOCS / 'baseline_hyperparameters_results.json',
    'svc': DOCS / 'linear_svc_comparison_results.json',
    'baseline_val': DOCS / 'baseline_val_metrics.json',
    'qwen_zero': DOCS / 'qwen_validation_zero_shot_metrics.json',
    'qwen_few': DOCS / 'qwen_validation_few_shot_metrics.json',
    'test': DOCS / 'test_repeat_metrics.json',
    'passport': DOCS / 'dataset_passport.json',
    'stress': DOCS / 'noise_robustness_current_metrics.json',
    'stress_context': DOCS / 'noise_robustness_current_context.json',
}
KEYS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')
VAL_NAMES = [
    ('Original baseline (fixed)', 'Baseline — Logistic Regression'),
    ('LogReg CV-selected (step 46, exploratory)', 'Logistic Regression — CV-selected'),
    ('LinearSVC CV-selected (exploratory)', 'LinearSVC — CV-selected'),
    ('Qwen zero-shot (fixed)', 'Qwen — zero-shot'),
    ('Qwen few-shot (fixed)', 'Qwen — few-shot'),
]
LABELS = ('negative', 'neutral', 'positive')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_hash(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        require(bool(fields), f'Нет заголовка в {path}')
        rows = list(reader)
    payload = [fields, [[row[field] for field in fields] for row in rows]]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def close(a, b, label):
    require(math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(float(a), float(b), abs_tol=0.000003, rel_tol=0), f'Несовпадение {label}: {a} и {b}')


def load():
    return {key: json.loads(path.read_text(encoding='utf-8')) for key, path in SOURCES.items()}


def validate(d):
    lr, svc, test = d['lr'], d['svc'], d['test']
    hashes = {s: csv_hash(DATA / f'{s}.csv') for s in ('train', 'val', 'test')}
    for split, value in hashes.items():
        require(value == d['passport']['canonical_sha256'][f'{split}.csv'], f'Набор {split} не совпадает с паспортом')
    require(test['context']['data_sha256'] == hashes, 'Повторный test относится к другим данным')
    for study in (lr, svc):
        require(study['train_canonical_sha256'] == hashes['train'] and study['val_canonical_sha256'] == hashes['val'], 'Хеши исследования не совпадают с данными')
        require(study['test_used'] is False and study['train_rows'] == 840 and study['val_rows'] == 180, 'Неверные границы исследования')
        require(study['cv_folds'] == 4 and len(study['all_trials']) == 12, 'Некорректный объём CV')
        winner = max(study['all_trials'], key=lambda x: x['mean_macro_f1'])
        require(winner['trial_id'] == study['best_trial_id'], 'Не совпадает лучший CV-вариант')
        close(winner['mean_macro_f1'], study['best_cv_mean_macro_f1'], 'лучшая CV-метрика')
    require(lr['cv_train_groups'] == svc['train_groups'] == 168 and svc['val_groups'] == 36, 'Некорректное число групп')
    require(svc['previous_lr_cv_best_trial_id'] == lr['best_trial_id'], 'SVC ссылается на другое исследование Logistic Regression')
    close(svc['previous_lr_cv_best_macro_f1'], lr['best_cv_mean_macro_f1'], 'CV Logistic Regression')
    inputs = {'train': hashes['train'], 'validation': hashes['val']}
    baseline = d['baseline_val']
    require(baseline['canonical_input_sha256'] == inputs, 'Метрики baseline относятся к другим данным')
    ctx = test['context']
    require(sha(ROOT / 'models/baseline_tfidf_lr.joblib') == baseline['model_sha256'] == ctx['baseline_model_sha256'], 'Хеш baseline не совпадает')
    require(sha(DOCS / 'qwen_few_shot_examples.json') == ctx['few_shot_examples_sha256'], 'Few-shot примеры отличаются')
    require(sha(ROOT / 'app/ml/qwen_model.py') == ctx['qwen_model_code_sha256'], 'Код Qwen отличается от test-оценки')
    for key, mode in (('qwen_zero', 'zero-shot'), ('qwen_few', 'few-shot')):
        q = d[key]
        require(q['canonical_input_sha256'] == inputs and q['mode'] == mode and q['model_revision'] == ctx['qwen_revision'], f'Метаданные Qwen {mode} не совпадают')
    val = svc['validation_comparison']
    refs = {
        'Original baseline (fixed)': lr['validation_comparison']['Original baseline (fixed)'],
        'LogReg CV-selected (step 46, exploratory)': lr['validation_comparison']['Baseline CV-selected (exploratory)'],
        'Qwen zero-shot (fixed)': lr['validation_comparison']['Qwen zero-shot (fixed)'],
        'Qwen few-shot (fixed)': lr['validation_comparison']['Qwen few-shot (fixed)'],
    }
    fixed = {'Original baseline (fixed)': baseline['metrics'], 'Qwen zero-shot (fixed)': d['qwen_zero'], 'Qwen few-shot (fixed)': d['qwen_few']}
    for name, _ in VAL_NAMES:
        row = val[name]
        require(row['n'] == 180 and row['groups'] == 36 and row['errors'] + round(180 * row['accuracy']) == 180, f'Некорректные данные {name}')
        for k in KEYS:
            require(0 <= row[k] <= 1, f'Некорректная метрика {name}: {k}')
            if name in refs:
                close(row[k], refs[name][k], f'{name}: {k}, исследования')
            if name in fixed:
                close(row[k], fixed[name][k], f'{name}: {k}, метрики validation')
    require(test['rows'] == 180 and test['groups'] == 36 and tuple(test['labels']) == LABELS, 'Некорректный объём или классы test')
    for name in ('baseline', 'qwen_few_shot'):
        row = test[name]
        cm = row['confusion_matrix']
        require(len(cm) == 3 and all(len(r) == 3 for r in cm) and sum(map(sum, cm)) == 180, f'Некорректная матрица {name}')
        correct = sum(cm[i][i] for i in range(3))
        require(row['errors'] == 180-correct, f'Некорректное число ошибок {name}')
        close(row['accuracy'], correct/180, f'test {name}: accuracy')
        for k in KEYS:
            require(0 <= row[k] <= 1, f'Некорректная метрика test {name}: {k}')
    paired = test['paired']
    require(paired['qwen_fixed'] + paired['common_errors'] == test['baseline']['errors'] and paired['qwen_new_errors'] + paired['common_errors'] == test['qwen_few_shot']['errors'], 'Парное сравнение ошибок test не сходится')
    validate_stress(d, hashes)
    return hashes


def validate_stress(d, hashes):
    """Проверить происхождение и пересчитать метрики по сохранённым ответам."""
    stress, context = d['stress'], d['stress_context']
    if stress['context'] != context:
        raise ValueError('Контекст стресс-теста в метриках и отдельном файле не совпадает')
    if context['dataset_canonical_sha256'] != hashes:
        raise ValueError('Стресс-тест выполнен на другом наборе данных')
    ctx = d['test']['context']
    for key in ('baseline_model_sha256', 'few_shot_examples_sha256', 'qwen_model_code_sha256', 'qwen_model', 'qwen_revision'):
        if context[key] != ctx[key]:
            raise ValueError(f'Контекст стресс-теста отличается от оценки: {key}')
    if sha(ROOT / 'scripts/evaluate_noise_robustness.py') != context['script_sha256']:
        raise ValueError('Скрипт стресс-теста изменился после выполнения')
    if stress['base_cases'] != 24 or stress['variants_per_case'] != 4 or stress['evaluations_per_model'] != 96:
        raise ValueError('Некорректный объём стресс-теста')
    path = DATA / 'noise_robustness_current_predictions.csv'
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    variants = ('clean', 'typos', 'noise', 'unusual')
    if len(rows) != 96 or len({r['id'] for r in rows}) != 96:
        raise ValueError('Неверное число строк или ID стресс-теста')
    groups = {}
    for r in rows:
        if r['variant'] not in variants or r['true_sentiment'] not in LABELS or r['baseline_prediction'] not in LABELS or r['qwen_prediction'] not in LABELS:
            raise ValueError(f"Недопустимая метка или вариант: {r['id']}")
        if r['variant'] in groups.setdefault(r['base_id'], {}):
            raise ValueError(f"Повтор варианта: {r['id']}")
        groups[r['base_id']][r['variant']] = r
    if len(groups) != 24 or any(set(group) != set(variants) for group in groups.values()):
        raise ValueError('Неверный состав групп стресс-теста')
    for group in groups.values():
        if len({r['brand'] for r in group.values()}) != 1 or len({r['true_sentiment'] for r in group.values()}) != 1:
            raise ValueError('Бренд или метка меняется внутри стресс-сценария')
    cases = [(r['id'], r['brand'], r['text'], r['true_sentiment']) for r in rows]
    digest = hashlib.sha256(json.dumps(cases, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    if digest != context['cases_sha256']:
        raise ValueError('Входные сообщения стресс-теста отличаются от контекста')
    for variant in variants:
        subset = [r for r in rows if r['variant'] == variant]
        for model, column in (('Baseline', 'baseline_prediction'), ('Qwen Few-shot', 'qwen_prediction')):
            pred = [r[column] for r in subset]
            truth = [r['true_sentiment'] for r in subset]
            correct = sum(a == b for a, b in zip(pred, truth))
            precision, recall, f1 = [], [], []
            for label in LABELS:
                tp = sum(p == label and t == label for p, t in zip(pred, truth))
                pcount = sum(p == label for p in pred)
                tcount = sum(t == label for t in truth)
                p = tp / pcount if pcount else 0
                r = tp / tcount if tcount else 0
                precision.append(p)
                recall.append(r)
                f1.append(2*p*r/(p+r) if p+r else 0)
            recorded = stress['grouped_metrics'][f'{variant}:{model}']
            if recorded['n'] != 24 or recorded['correct'] != correct:
                raise ValueError(f'Число ответов стресс-теста не совпадает: {variant}, {model}')
            for key, actual in (('accuracy', correct/24), ('macro_precision', sum(precision)/3), ('macro_recall', sum(recall)/3), ('macro_f1', sum(f1)/3)):
                close(recorded[key], actual, f'стресс-тест {variant}, {model}, {key}')
    return stress['grouped_metrics']


def render(d, hashes):
    lr, svc, test = d['lr'], d['svc'], d['test']
    val = svc['validation_comparison']
    lb = next(x for x in lr['all_trials'] if x['trial_id'] == lr['best_trial_id'])
    sb = next(x for x in svc['all_trials'] if x['trial_id'] == svc['best_trial_id'])
    f = lambda n: f'{n:.4f}'
    lines = [
        '# Итоговый сравнительный анализ моделей', '',
        '**Исполнитель:** ML-инженер. Данные — синтетические русскоязычные сообщения о четырёх брендах.', '',
        '## Протокол', '',
        '- Train: 840 сообщений / 168 сценариев; validation: 180 / 36; test: 180 / 36.',
        '- Для Logistic Regression и LinearSVC исследовано по 12 конфигураций; выбор — по 4-фолдовой групповой кросс-валидации на train. TF-IDF обучается внутри каждого фолда.',
        '- Validation использовалась для исследования и сравнения. Qwen zero-shot и few-shot — режимы одной исходной модели; её веса на этих данных не дообучались.',
        '- Test ранее использовался и был просмотрен. Ниже приведена повторная оценка baseline и Qwen few-shot; это не новая независимая оценка.', '',
        '## Подбор на train', '',
        '| Модель | Вариант | Средняя Macro F1 CV | SD по 4 фолдам |',
        '|---|---|---:|---:|',
        f'| Logistic Regression | `{lr["best_trial_id"]}` | {f(lb["mean_macro_f1"])} | {f(lb["std_macro_f1"])} |',
        f'| LinearSVC | `{svc["best_trial_id"]}` | {f(sb["mean_macro_f1"])} | {f(sb["std_macro_f1"])} |', '',
        'SD показывает разброс между фолдами; это не доверительный интервал.', '',
        '## Сравнение на validation', '',
        '| Модель / режим | Macro F1 | Accuracy | Macro Precision | Macro Recall | Ошибок из 180 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for key, title in VAL_NAMES:
        r = val[key]
        lines.append(f'| {title} | {f(r["macro_f1"])} | {f(r["accuracy"])} | {f(r["macro_precision"])} | {f(r["macro_recall"])} | {r["errors"]} |')
    lines += ['', '## Повторная оценка на test', '',
        'Оценка выполнена после того, как test и его ошибки уже были известны.', '',
        '| Модель | Macro F1 | Accuracy | Macro Precision | Macro Recall | Ошибок из 180 |',
        '|---|---:|---:|---:|---:|---:|']
    for key, title in (('baseline', 'Baseline — Logistic Regression'), ('qwen_few_shot', 'Qwen — few-shot')):
        r = test[key]
        lines.append(f'| {title} | {f(r["macro_f1"])} | {f(r["accuracy"])} | {f(r["macro_precision"])} | {f(r["macro_recall"])} | {r["errors"]} |')
    pair = test['paired']
    lines += ['', f'Qwen исправила {pair["qwen_fixed"]} ошибок baseline, допустила {pair["qwen_new_errors"]} новых; общих ошибок — {pair["common_errors"]}.', '',
        '## Устойчивость к шуму и нетипичным формулировкам', '',
        'Контролируемый стресс-набор содержит 24 вручную составленных случая; четыре варианта каждого зависимы. По каждому типу — 24 сообщения.', '',
        '| Тип входа | Baseline Macro F1 | Qwen few-shot Macro F1 |',
        '|---|---:|---:|',
        *[f'| {title} | {f(d["stress"]["grouped_metrics"][f"{variant}:Baseline"]["macro_f1"])} | {f(d["stress"]["grouped_metrics"][f"{variant}:Qwen Few-shot"]["macro_f1"])} |' for variant, title in (('clean', 'Обычный'), ('typos', 'Опечатки'), ('noise', 'Шум'), ('unusual', 'Нетипичная формулировка'))], '',
        'Набор мал и подобран вручную; результаты описывают только эти случаи и не подтверждают качество на реальном потоке.', '',
        '## Выводы и ограничения', '',
        '- Qwen few-shot — основной исследуемый LLM-подход в рамках задания. На этой validation у него максимальная Macro F1; на повторно использованном test результат baseline выше.',
        '- CV-selected варианты классических моделей исследовательские, не внедрены и не оценивались в данной повторной оценке test.',
        '- Данные синтетические; пять вариантов одного сценария зависимы. На validation и test по 36 групп.',
        '- Все 1200 сообщений прошли ручную проверку; при последующей проверке 579 исходные метки были видны проверяющему. Это не слепая разметка.',
        '- Итоги не доказывают превосходство на реальных сообщениях. Для независимой оценки требуется новая выборка, собранная и размеченная независимо.',
        '- Показатели времени и ресурсов приводятся в отдельных отчётах.', '',
        '## Источники', '',
        '- `docs/baseline_hyperparameters_results.json`, `docs/linear_svc_comparison_results.json`.',
        '- `docs/baseline_val_metrics.json`, `docs/qwen_validation_zero_shot_metrics.json`, `docs/qwen_validation_few_shot_metrics.json`.',
        '- `docs/test_repeat_metrics.json`, `docs/test_repeat_report.md`, `docs/dataset_passport.json`.',
        '- `docs/noise_robustness_current_metrics.json`, `docs/noise_robustness_current_report.md`, `data/processed/noise_robustness_current_predictions.csv`.', '',
        'Сводка построена из сохранённых результатов; данный скрипт не запускает обучение или инференс.', '']
    summary = {
        'kind': 'retrospective_comparison', 'executor': 'ML-инженер',
        'training_or_inference_by_this_script': False, 'test_is_repeat_and_previously_seen': True,
        'canonical_dataset_sha256': hashes,
        'logreg_cv_best': {'trial_id': lr['best_trial_id'], 'macro_f1': lb['mean_macro_f1'], 'std': lb['std_macro_f1']},
        'linear_svc_cv_best': {'trial_id': svc['best_trial_id'], 'macro_f1': sb['mean_macro_f1'], 'std': sb['std_macro_f1']},
        'validation_comparison': val,
        'repeat_test_comparison': {k: test[k] for k in ('baseline', 'qwen_few_shot', 'paired')},
        'source_json_sha256': {name: sha(path) for name, path in SOURCES.items()},
        'robustness_included': True,
        'robustness_grouped_metrics': d['stress']['grouped_metrics'],
        'robustness_predictions_sha256': sha(DATA / 'noise_robustness_current_predictions.csv'),
    }
    return '\n'.join(lines), summary


def main():
    parser = argparse.ArgumentParser(description='Итоговое сравнение по сохранённым результатам')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    data = load()
    hashes = validate(data)
    print('Проверено: train 840/168 групп, validation и test 180/36 групп')
    print('CV, validation, повторный test и хеши согласованы; стресс-метрики сверены с предсказаниями')
    print('Test ранее использовался. Обучение и инференс не запускаются.')
    if args.run:
        report, summary = render(data, hashes)
        (DOCS / 'final_model_comparison_report.md').write_text(report, encoding='utf-8')
        (DOCS / 'final_model_comparison_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print('Обновлены: docs/final_model_comparison_report.md, docs/final_model_comparison_summary.json')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f'ОШИБКА ПРОВЕРКИ: {exc}') from exc
