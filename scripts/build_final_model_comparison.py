#!/usr/bin/env python3
"""Шаг 48 (ML-инженер): воспроизводимая сводка уже проведённых экспериментов.

Запуск из корня monitoring_system:
    python scripts/build_final_model_comparison.py --check
    python scripts/build_final_model_comparison.py --run

Не запускает обучение и инференс, не изменяет исходные метрики / train / val / test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
REQUIRED = {
    'lr_study': DOCS / 'baseline_hyperparameters_results.json',
    'svc_study': DOCS / 'linear_svc_comparison_results.json',
    'baseline_val': DOCS / 'baseline_val_metrics.json',
    'qwen_zero_val': DOCS / 'qwen_val_zero_shot_metrics.json',
    'qwen_few_val': DOCS / 'qwen_val_few_shot_metrics.json',
    'baseline_test': DOCS / 'baseline_test_metrics.json',
    'qwen_few_test': DOCS / 'qwen_test_few_shot_metrics.json',
    'robustness': DOCS / 'noise_robustness_metrics.json',
}
VAL_NAMES = [
    'Original baseline (fixed)',
    'LogReg CV-selected (step 46, exploratory)',
    'LinearSVC CV-selected (exploratory)',
    'Qwen zero-shot (fixed)',
    'Qwen few-shot (fixed)',
]
KEYS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')


def read_inputs():
    data = {}
    for name, path in REQUIRED.items():
        if not path.is_file():
            raise FileNotFoundError(f'Нет входного файла: {path.relative_to(ROOT)}')
        data[name] = json.loads(path.read_text(encoding='utf-8'))
    return data


def close(a, b, context, tol=0.000003):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol):
        raise ValueError(f'Несогласованные данные ({context}): {a} != {b}')


def verify(data):
    lr = data['lr_study']
    svc = data['svc_study']
    for attr, expect in [('train_rows', 840), ('val_rows', 180)]:
        assert lr[attr] == svc[attr] == expect, f'Неверные объёмы: {attr}'
    assert svc['train_groups'] == lr['cv_train_groups'] == 168
    assert svc['val_groups'] == 36
    for key in ('train_sha256', 'val_sha256'):
        assert lr[key] == svc[key], f'Данные исследований расходятся: {key}'
    assert len(lr['all_trials']) == len(svc['all_trials']) == 12
    assert lr['test_used'] is False and svc['test_used'] is False
    assert svc['no_existing_models_or_data_changed'] is True
    lr_win = max(lr['all_trials'], key=lambda r: r['mean_macro_f1'])
    svc_win = max(svc['all_trials'], key=lambda r: r['mean_macro_f1'])
    assert lr_win['trial_id'] == lr['best_trial_id']
    assert svc_win['trial_id'] == svc['best_trial_id']
    close(lr_win['mean_macro_f1'], lr['best_cv_mean_macro_f1'], 'LogReg CV best')
    close(svc_win['mean_macro_f1'], svc['best_cv_mean_macro_f1'], 'SVC CV best')

    val = svc['validation_comparison']
    for n in VAL_NAMES:
        assert n in val, f'Нет оценки на validation: {n}'
        assert val[n]['n'] == 180 and val[n]['groups'] == 36
        assert val[n]['errors'] + round(val[n]['accuracy'] * 180) == 180
    counterparts = {
        'Original baseline (fixed)': lr['validation_comparison']['Original baseline (fixed)'],
        'LogReg CV-selected (step 46, exploratory)': lr['validation_comparison']['Baseline CV-selected (exploratory)'],
        'Qwen zero-shot (fixed)': lr['validation_comparison']['Qwen zero-shot (fixed)'],
        'Qwen few-shot (fixed)': lr['validation_comparison']['Qwen few-shot (fixed)'],
    }
    for label, ref in counterparts.items():
        for key in KEYS:
            close(val[label][key], ref[key], f'{label}, {key}')

    fixed_val = {
        'Original baseline (fixed)': data['baseline_val']['metrics'],
        'Qwen zero-shot (fixed)': data['qwen_zero_val'],
        'Qwen few-shot (fixed)': data['qwen_few_val'],
    }
    for name, metrics in fixed_val.items():
        for key in KEYS:
            close(val[name][key], metrics[key], f'Зафиксированный val: {name}, {key}')

    for name in ('baseline_test', 'qwen_few_test'):
        record = data[name]
        assert record['dataset'] == 'test_final.csv'
        assert record['rows'] == 180 and record['groups'] == 36
        cm = record['confusion_matrix']
        assert len(cm) == 3 and all(len(row) == 3 for row in cm)
        assert sum(sum(row) for row in cm) == 180
        assert sum(cm[i][i] for i in range(3)) == record['correct']
        close(record['accuracy'], record['correct']/180, f'{name}: accuracy')
        assert record['labels'] == ['negative', 'neutral', 'positive']
        assert 0 <= record['macro_f1'] <= 1

    noise = data['robustness']
    assert noise['base_cases'] == 24 and noise['variants_per_case'] == 4
    assert noise['evaluations_per_model'] == 96
    for perturbation in ('clean', 'typos', 'noise', 'unusual'):
        for model in ('Baseline', 'Qwen Few-shot'):
            assert noise['grouped_metrics'][f'{perturbation}:{model}']['n'] == 24


def fmt(x):
    return f'{float(x):.4f}'


def fmt_delta(x):
    return f'{x:+.4f}'


def render(data):
    lr, svc = data['lr_study'], data['svc_study']
    val = svc['validation_comparison']
    basetest, qtest = data['baseline_test'], data['qwen_few_test']
    robustness = data['robustness']
    diff_val = val['Qwen few-shot (fixed)']['macro_f1'] - val['Original baseline (fixed)']['macro_f1']
    diff_test = qtest['macro_f1'] - basetest['macro_f1']

    md = [
        '# Дополнительный этап 2 — итоговый сравнительный анализ моделей',
        '',
        '**Исполнитель: ML-инженер.** **Данные:** синтетические русскоязычные сообщения о четырёх брендах.',
        '',
        '## Цель и границы исследования',
        '',
        'Сопоставлены три классификатора: TF-IDF + Logistic Regression, TF-IDF + LinearSVC и Qwen2.5-1.5B-Instruct. '
        'Для Qwen рассмотрены два режима **одной** языковой модели: zero-shot и few-shot. '
        'Исходная baseline сохранена; изученные дополнительные конфигурации не внедрялись в приложение.',
        '',
        f'- **Train:** 840 сообщений / 168 исходных сценариев; **validation:** 180 / 36; **test:** 180 / 36.',
        '- **Validation** использована для сравнительных исследований; параметры классических моделей в шагах 46 и 47 '
        'отбирались только по StratifiedGroupKFold на train (4 фолда).',
        '- **Test**: ниже приведены только ранее зафиксированные результаты однократной оценки baseline и Qwen Few-shot. '
        'Новые модели на test не оценивались.',
        '- Исследования 46–48 проведены после того, как исходные результаты test стали известны, '
        'поэтому их нельзя трактовать как новую независимую проверку гипотез или качества.',
        '',
        '## 1. Подбор параметров на train',
        '',
        '| Классификатор | Вариант | Лучшая конфигурация | Средняя Macro F1 (CV) | SD по 4 фолдам |',
        '|---|---|---|---:|---:|',
    ]
    lr_best = next(x for x in lr['all_trials'] if x['trial_id']==lr['best_trial_id'])
    svc_best = next(x for x in svc['all_trials'] if x['trial_id']==svc['best_trial_id'])
    md.append(f'| Logistic Regression | Исходная | word (1,2), min_df=2, C=1 | {fmt(lr["original_baseline_cv_mean_macro_f1"])} | — |')
    md.append(f'| Logistic Regression | CV-selected | `{lr["best_trial_id"]}` | {fmt(lr_best["mean_macro_f1"])} | {fmt(lr_best["std_macro_f1"])} |')
    md.append(f'| LinearSVC | CV-selected | `{svc["best_trial_id"]}` | {fmt(svc_best["mean_macro_f1"])} | {fmt(svc_best["std_macro_f1"])} |')
    md += [
        '',
        f'Для Logistic Regression исследовано **{len(lr["all_trials"])}** конфигураций; '
        f'для LinearSVC — **{len(svc["all_trials"])}**. '
        'Различие лучших средних CV-показателей небольшое, а SD отражает вариативность между четырьмя фолдами, '
        'не доверительный интервал и не подтверждение статистической значимости.',
        '',
        '## 2. Сравнение на validation — описательная оценка',
        '',
        '| Модель / режим | Macro F1 | Accuracy | Macro Precision | Macro Recall | Ошибок из 180 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    display = {
        'Original baseline (fixed)': 'Logistic Regression — исходная',
        'LogReg CV-selected (step 46, exploratory)': 'Logistic Regression — CV-selected (исслед.)',
        'LinearSVC CV-selected (exploratory)': 'LinearSVC — CV-selected (исслед.)',
        'Qwen zero-shot (fixed)': 'Qwen — zero-shot',
        'Qwen few-shot (fixed)': 'Qwen — few-shot',
    }
    for name in VAL_NAMES:
        row = val[name]
        md.append(f'| {display[name]} | {fmt(row["macro_f1"])} | {fmt(row["accuracy"])} | '
                  f'{fmt(row["macro_precision"])} | {fmt(row["macro_recall"])} | {row["errors"]} |')
    md += [
        '',
        f'На validation **Qwen Few-shot** имеет максимальную Macro F1: '
        f'**{fmt(val["Qwen few-shot (fixed)"]["macro_f1"])}**, '
        f'что на **{fmt_delta(diff_val)}** выше исходной baseline. '
        f'Среди классических вариантов лучшая LinearSVC достигает '
        f'**{fmt(val["LinearSVC CV-selected (exploratory)"]["macro_f1"])}**. '
        'Эта таблица не является финальным рейтингом на независимой тестовой выборке.',
        '',
        '## 3. Исходная финальная оценка на test — фиксированные модели',
        '',
        '**Ниже не выполнялась повторная оценка**: только перенесены сохранённые метрики исходного тестирования.',
        '',
        '| Модель | Macro F1 | Accuracy | Macro Precision | Macro Recall | Ошибок из 180 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for title, rec in [('Logistic Regression — исходная baseline', basetest), ('Qwen — few-shot', qtest)]:
        md.append(f'| {title} | {fmt(rec["macro_f1"])} | {fmt(rec["accuracy"])} | '
                  f'{fmt(rec["macro_precision"])} | {fmt(rec["macro_recall"])} | {180-rec["correct"]} |')
    md += [
        '',
        f'На исходном test выше **baseline**: Macro F1 = **{fmt(basetest["macro_f1"])}** '
        f'против **{fmt(qtest["macro_f1"])}** у Qwen Few-shot. '
        f'Разность Qwen − baseline = **{fmt_delta(diff_test)}**. '
        'Qwen на test исправила девять ошибок baseline, но допустила пятнадцать собственных новых ошибок '
        '(пять ошибок общие); это показывает, что модели ошибаются на разных примерах.',
        '',
        'У Qwen Few-shot на test заметная проблема с частью положительных сообщений: '
        '**9 positive → neutral**. При этом данные синтетические, а всего в test 36 исходных сценариев; '
        'на основании одной выборки нельзя надёжно установить, почему порядок моделей изменился между validation и test.',
        '',
        '## 4. Дополнительная оценка устойчивости (шаг 44)',
        '',
        'Отдельный контролируемый стресс-набор: 24 исходных вручную составленных случая, четыре версии каждого '
        '(96 сообщений для модели). Эти версии связаны и **не** считаются 96 независимыми случаями.',
        '',
        '| Тип входа | Baseline Macro F1 | Qwen Few-shot Macro F1 |',
        '|---|---:|---:|',
    ]
    labels={'clean':'Обычный','typos':'Опечатки','noise':'Шум','unusual':'Нетипичная формулировка'}
    for key,title in labels.items():
        b=robustness['grouped_metrics'][f'{key}:Baseline']['macro_f1']
        q=robustness['grouped_metrics'][f'{key}:Qwen Few-shot']['macro_f1']
        md.append(f'| {title} | {fmt(b)} | {fmt(q)} |')
    md += [
        '',
        'На данном специально подобранном стресс-наборе Qwen устойчивее, прежде всего к необычным формулировкам. '
        'Это дополнительный диагностический результат, а не доказательство превосходства на потоке реальных сообщений. '
        'Не используем стресс-набор для изменения модели или подбора нового few-shot промпта.',
        '',
        '## 5. Выбор основного исследуемого подхода и практический вывод',
        '',
        '**Qwen Few-shot сохраняется основной исследуемой моделью потому, что задача курсовой '
        'предусматривает zero-shot / few-shot LLM, а не потому, что она показала лучший test Macro F1.** '
        'Это важное разграничение: в рамках исходной тестовой оценки лучше оказалась baseline.',
        '',
        'Рекомендуемый вариант представления системы в отчёте:',
        '',
        '- **Qwen Few-shot** — основная LLM для демонстрации подхода, с зафиксированными шестью примерами из train.',
        '- **TF-IDF + Logistic Regression** — сохранённая конкурентоспособная простая baseline; '
        'её итоговое качество на test выше, и это нужно показать без оговорок.',
        '- **TF-IDF + LinearSVC** — дополнительный исследовательский алгоритм; '
        'его прототип не проходил финального независимого тестирования и не внедрён.',
        '- Реальный выбор продукционной модели потребует отдельной проверки на новых реальных данных '
        'и оценки задержки/потребления ресурсов; эти параметры здесь не сравнивались систематически.',
        '',
        '## 6. Ограничения, воспроизводимость и научная корректность',
        '',
        '1. Все сообщения синтетические, а часть меток проверена лишь автоматическим скринингом.',
        '2. Каждый исходный сценарий порождает пять связанных вариантов; на validation и test по 36 групп, '
        'а не по 180 независимых смысловых наблюдений.',
        '3. Сравнения после просмотра test ретроспективны; изменения параметров, выбор основной модели '
        'или пересчёт test по дополнительным исследованиям не выполнялись.',
        '4. CV проведена на train с группировкой по сценарию; TF-IDF обучалась отдельно внутри фолдов.',
        '5. LinearSVC и CV-selected LogReg не имеют независимых test-метрик, '
        'поэтому в тестовую таблицу не включены.',
        '6. Колебания между validation и test и малое число независимых групп не позволяют говорить '
        'о статистически доказанном превосходстве какой-либо архитектуры.',
        '7. Латентность API, пропускная способность и RAM/CPU/GPU — предмет отдельного этапа по производительности.',
        '',
        '## 7. Источники результатов',
        '',
        '- `docs/baseline_hyperparameters_results.json` и `docs/baseline_hyperparameters_report.md` (шаг 46).',
        '- `docs/linear_svc_comparison_results.json` и `docs/linear_svc_comparison_report.md` (шаг 47).',
        '- `docs/baseline_val_metrics.json`, `docs/qwen_val_zero_shot_metrics.json`, `docs/qwen_val_few_shot_metrics.json`.',
        '- `docs/baseline_test_metrics.json`, `docs/qwen_test_few_shot_metrics.json`, `docs/model_comparison_test.md`.',
        '- `docs/noise_robustness_metrics.json`, `docs/model_subgroups_quality_report.md`, '
        '`docs/baseline_interpretability_report.md` (дополнительный этап 1).',
        '',
        '**Выполненные действия в шаге 48:** сопоставление и проверка уже записанных метрик, '
        'формирование сводного отчёта. Обучение, инференс, подбор параметров и изменение test не выполнялись.',
        '',
    ]
    summary = {
        'step':'48', 'executor':'ML-инженер',
        'kind':'retrospective_synthesis_of_frozen_results',
        'new_training_or_inference':False,
        'test_recomputed':False,
        'train_groups':168,'validation_groups':36,'test_groups':36,
        'train_sha256':lr['train_sha256'], 'validation_sha256':lr['val_sha256'],
        'logreg_cv_best': {'trial_id':lr['best_trial_id'],'macro_f1':lr_best['mean_macro_f1']},
        'linear_svc_cv_best': {'trial_id':svc['best_trial_id'],'macro_f1':svc_best['mean_macro_f1']},
        'validation_comparison':val,
        'original_final_test_comparison':{
            'baseline': {k:basetest[k] for k in KEYS},
            'qwen_few_shot': {k:qtest[k] for k in KEYS},
        },
        'validation_qwen_minus_baseline_macro_f1':diff_val,
        'final_test_qwen_minus_baseline_macro_f1':diff_test,
        'noise_macro_f1': {k:{m: robustness['grouped_metrics'][f'{k}:{m}']['macro_f1']
                               for m in ('Baseline','Qwen Few-shot')}
                           for k in labels},
        'source_json_sha256': {k:hashlib.sha256(path.read_bytes()).hexdigest() for k,path in REQUIRED.items()},
        'conclusion':'Qwen primary per course assignment; baseline highest on original held-out test',
    }
    return '\n'.join(md), summary


def main():
    parser=argparse.ArgumentParser(description='Шаг 48: итоговое сравнение моделей на основе сохранённых результатов')
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--check', action='store_true', help='Только проверка источников')
    choice.add_argument('--run', action='store_true', help='Проверка и формирование двух отчётных файлов')
    args=parser.parse_args()
    data=read_inputs()
    verify(data)
    print('=== ШАГ 48: ПРОВЕРКА СРАВНИТЕЛЬНОГО ОТЧЁТА ===')
    print('Источников: 8 JSON; контрольные хеши train/val шагов 46–47 совпадают')
    print('Train: 840 / 168 групп; validation: 180 / 36 групп; test: 180 / 36 групп')
    print('LogReg: 12 CV-вариантов; LinearSVC: 12 CV-вариантов; результаты val сверены')
    print('Оригинальный test: только сохранённые результаты baseline и Qwen Few-shot')
    print('Обучение / инференс НЕ запускаются; исходные модели, данные и метрики НЕ меняются')
    if args.check:
        return
    report, summary=render(data)
    report_path=DOCS / 'final_model_comparison_report.md'
    summary_path=DOCS / 'final_model_comparison_summary.json'
    report_path.write_text(report,encoding='utf-8')
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    print('\n=== ИТОГИ ===')
    print('Validation: Qwen Few-shot F1=0.9165 (лучший из пяти рассмотренных вариантов)')
    print('Исходный test: baseline F1=0.9229; Qwen Few-shot F1=0.8896')
    print('Основная исследуемая модель Qwen — по постановке задания, не как победитель test')
    print(f'Отчёт: {report_path.relative_to(ROOT)}')
    print(f'Машиночитаемая сводка: {summary_path.relative_to(ROOT)}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, AssertionError, TypeError) as exc:
        raise SystemExit(f'ОШИБКА ПРОВЕРКИ: {exc}') from exc
