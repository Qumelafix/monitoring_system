#!/usr/bin/env python3
"""Повторная описательная оценка сохранённой baseline и Qwen few-shot на test.csv."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data/processed'
DOCS = ROOT / 'docs'
MODEL = ROOT / 'models/baseline_tfidf_lr.joblib'
EXAMPLES = DOCS / 'qwen_few_shot_examples.json'
PASSPORT = DOCS / 'dataset_passport.json'
BASE_METRICS = DOCS / 'baseline_val_metrics.json'
QWEN_METRICS = DOCS / 'qwen_validation_few_shot_metrics.json'
PRED = DATA / 'test_repeat_predictions.csv'
STATE = DOCS / 'test_repeat_state.json'
METRICS = DOCS / 'test_repeat_metrics.json'
REPORT = DOCS / 'test_repeat_report.md'
LABELS = ('negative', 'neutral', 'positive')
BRANDS = ('Apple', 'Samsung', 'Xiaomi', 'Huawei')
FIELDS = ('id','group_id','brand','text','true_sentiment','baseline_prediction','qwen_prediction')
EXAMPLE_IDS = ('S002_V0','S028_V0','S013_V0','S022_V0','S016_V0','S034_V0')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(name, size):
    path = DATA / f'{name}.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if not {'id','group_id','brand','text','sentiment','split'}.issubset(fields):
            raise ValueError(f'Отсутствуют обязательные столбцы: {path}')
        rows = list(reader)
    if len(rows) != size or len({r['id'] for r in rows}) != size:
        raise ValueError(f'Неправильное количество строк или повторяющиеся ID: {path}')
    if any(r['split'] != name or r['sentiment'] not in LABELS or r['brand'] not in BRANDS or not r['text'].strip() or not r['group_id'].strip() for r in rows):
        raise ValueError(f'Некорректная запись: {path}')
    content = [fields, [[r[field] for field in fields] for r in rows]]
    canonical = hashlib.sha256(json.dumps(content, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
    return rows, canonical


def load_inputs():
    import joblib
    import sklearn
    import torch
    import transformers
    import app.ml.qwen_model as qwen
    splits = {}
    hashes = {}
    for name, size in (('train',840), ('val',180), ('test',180)):
        splits[name], hashes[name] = read_split(name, size)
    for a,b in (('train','val'), ('train','test'), ('val','test')):
        if {r['id'] for r in splits[a]} & {r['id'] for r in splits[b]} or {r['group_id'] for r in splits[a]} & {r['group_id'] for r in splits[b]}:
            raise ValueError(f'Пересечение ID или групп между {a} и {b}')
    passport = json.loads(PASSPORT.read_text(encoding='utf-8'))
    for name in splits:
        if hashes[name] != passport['canonical_sha256'][name + '.csv']:
            raise ValueError(f'Хеш {name}.csv не совпадает с паспортом')
    baseline = json.loads(BASE_METRICS.read_text(encoding='utf-8'))
    if baseline['canonical_input_sha256'] != {'train':hashes['train'], 'validation':hashes['val']} or baseline['model_sha256'] != sha(MODEL):
        raise ValueError('Baseline или её обучающие данные не совпадают с validation-отчётом')
    qmetrics = json.loads(QWEN_METRICS.read_text(encoding='utf-8'))
    if qmetrics['canonical_input_sha256'] != {'train':hashes['train'], 'validation':hashes['val']} or qmetrics['model_revision'] != qwen.MODEL_REVISION or qmetrics['mode'] != 'few-shot':
        raise ValueError('Qwen validation-метрики не соответствуют данным, режиму или ревизии')
    examples = json.loads(EXAMPLES.read_text(encoding='utf-8'))
    if tuple(e['id'] for e in examples) != EXAMPLE_IDS:
        raise ValueError('Few-shot примеры отличаются от зафиксированных')
    train_by_id = {r['id']:r for r in splits['train']}
    for e in examples:
        r = train_by_id.get(e['id'])
        if r is None or any(e[k] != r[k] for k in ('id','group_id','brand','text','sentiment')):
            raise ValueError(f'Few-shot пример не совпадает с train: {e["id"]}')
    context = {'data_sha256':hashes, 'baseline_model_sha256':sha(MODEL),
               'few_shot_examples_sha256':sha(EXAMPLES), 'qwen_model_code_sha256':sha(ROOT / 'app/ml/qwen_model.py'),
               'qwen_model':qwen.MODEL_NAME, 'qwen_revision':qwen.MODEL_REVISION,
               'device':'mps' if torch.backends.mps.is_available() else 'cpu',
               'python':platform.python_version(), 'torch':torch.__version__,
               'transformers':transformers.__version__, 'scikit_learn':sklearn.__version__, 'joblib':joblib.__version__}
    return splits, examples, context


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2); f.write('\n')
    os.replace(tmp,path)


def atomic_csv(rows):
    tmp = PRED.with_name(PRED.name + '.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    os.replace(tmp,PRED)


def compute(rows, key):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
    y = [r['true_sentiment'] for r in rows]; p = [r[key] for r in rows]
    return {'accuracy':float(accuracy_score(y,p)), 'macro_precision':float(precision_score(y,p,labels=LABELS,average='macro',zero_division=0)), 'macro_recall':float(recall_score(y,p,labels=LABELS,average='macro',zero_division=0)), 'macro_f1':float(f1_score(y,p,labels=LABELS,average='macro',zero_division=0)), 'errors':sum(a!=b for a,b in zip(y,p)), 'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist(), 'per_class':classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true'); group.add_argument('--run',action='store_true')
    args = parser.parse_args()
    splits, examples, context = load_inputs()
    print('Train / validation / test: 840 / 180 / 180; пересечение групп: 0')
    print('Хеши данных, baseline и конфигурация Qwen соответствуют проверенным артефактам')
    print('ПОВТОРНАЯ оценка: test уже использовался и был просмотрен ранее.')
    if args.check:
        print('Проверка завершена; модели не запускались, файлы не созданы.')
        return
    if METRICS.exists() or REPORT.exists():
        raise FileExistsError('Готовый отчёт уже существует; перенесите его перед новым экспериментом.')
    if PRED.exists() and not STATE.exists():
        raise ValueError('Обнаружен checkpoint без информации о контексте; остановлено.')
    if STATE.exists():
        saved = json.loads(STATE.read_text(encoding='utf-8'))
        if saved != context:
            raise ValueError('Checkpoint относится к другим данным, коду, модели или окружению.')
    else:
        atomic_json(STATE, context)
    import joblib
    import app.ml.qwen_model as qwen
    test = splits['test']
    rows = [{'id':r['id'],'group_id':r['group_id'],'brand':r['brand'],'text':r['text'],
             'true_sentiment':r['sentiment'],'baseline_prediction':'','qwen_prediction':''} for r in test]
    if PRED.exists():
        with PRED.open(encoding='utf-8-sig',newline='') as f:
            old = list(csv.DictReader(f))
        if len(old) != len(rows):
            raise ValueError('Checkpoint имеет неверное количество строк')
        for r, prior in zip(rows,old):
            for key in ('id','group_id','brand','text','true_sentiment'):
                if r[key] != prior.get(key):
                    raise ValueError(f'Checkpoint не соответствует test: {r["id"]}')
            for key in ('baseline_prediction','qwen_prediction'):
                r[key] = prior.get(key,'')
                if r[key] and r[key] not in LABELS:
                    raise ValueError(f'Неизвестная метка в checkpoint: {r["id"]}')
    if not all(r['baseline_prediction'] in LABELS for r in rows):
        pipeline = joblib.load(MODEL)  # Only from the trusted project repository.
        predictions = pipeline.predict([r['text'] for r in rows])
        for r,p in zip(rows,predictions):
            if p not in LABELS: raise ValueError(f'Неизвестная метка baseline: {p!r}')
            r['baseline_prediction'] = str(p)
        atomic_csv(rows)
    pending = sum(r['qwen_prediction'] not in LABELS for r in rows)
    print(f'Baseline: {len(rows)}/{len(rows)}; Qwen осталось: {pending}')
    if pending:
        qwen.EXAMPLES = [(e['brand'],e['text'],e['sentiment']) for e in examples]
        classifier = qwen.QwenClassifier()
        for i,r in enumerate(rows,1):
            if r['qwen_prediction'] in LABELS: continue
            prediction = classifier.predict(r['text'],r['brand'],'few-shot')
            if prediction not in LABELS: raise ValueError(f'Неизвестная метка Qwen: {prediction!r}')
            r['qwen_prediction'] = prediction
            atomic_csv(rows)
            if i % 10 == 0 or i == len(rows): print(f'Qwen: {i}/{len(rows)}',flush=True)
    b=compute(rows,'baseline_prediction'); q=compute(rows,'qwen_prediction')
    bbad={r['id'] for r in rows if r['true_sentiment']!=r['baseline_prediction']}
    qbad={r['id'] for r in rows if r['true_sentiment']!=r['qwen_prediction']}
    result={'scope':'повторная описательная оценка на ранее использовавшейся тестовой выборке',
            'created_at_utc':datetime.now(timezone.utc).isoformat(),'rows':len(rows),
            'groups':len({r['group_id'] for r in rows}),'context':context,'labels':list(LABELS),
            'baseline':b,'qwen_few_shot':q,'paired':{'qwen_fixed':len(bbad-qbad),'qwen_new_errors':len(qbad-bbad),'common_errors':len(bbad&qbad)},
            'limitations':['Тест уже использовался; повторная оценка не является новой независимой проверкой.',
                           'Датасет синтетический; сообщения в одной группе зависимы.',
                           'Часть ручной проверки выполнена при видимых исходных метках.']}
    lines=['# Повторное сравнение моделей на тестовой выборке','',
           'Тест уже использовался и его ошибки изучались. Это повторная описательная оценка, а не новая независимая проверка.', '',
           f'Сообщений: {len(rows)}; групп сценариев: {result["groups"]}. Baseline обучена на train; Qwen использует зафиксированные примеры из train.', '',
           '| Метрика | Baseline | Qwen few-shot |','|---|---:|---:|']
    for label,key in (('Accuracy','accuracy'),('Macro Precision','macro_precision'),('Macro Recall','macro_recall'),('Macro F1','macro_f1')):
        lines.append(f'| {label} | {b[key]:.4f} | {q[key]:.4f} |')
    lines += [f'| Ошибок | {b["errors"]} | {q["errors"]} |','']
    for title,m in (('Baseline',b),('Qwen few-shot',q)):
        lines += [f'## Матрица ошибок: {title}','','Строки — истинные метки, столбцы — предсказания.','','| Истина / прогноз | negative | neutral | positive |','|---|---:|---:|---:|']
        for label,values in zip(LABELS,m['confusion_matrix']):
            lines.append('| ' + label + ' | ' + ' | '.join(str(x) for x in values) + ' |')
        lines.append('')
    lines += ['## Ошибки Qwen','','| ID | Бренд | Истина | Qwen | Baseline | Текст |','|---|---|---|---|---|---|']
    for r in rows:
        if r['true_sentiment'] != r['qwen_prediction']:
            vals = [r[k] for k in ('id','brand','true_sentiment','qwen_prediction','baseline_prediction','text')]
            lines.append('| ' + ' | '.join(str(v).replace('|','\\|').replace('\n',' ') for v in vals) + ' |')
    lines += ['',f'Qwen исправила {len(bbad-qbad)} ошибок baseline, допустила {len(qbad-bbad)} новых; общих ошибок: {len(bbad&qbad)}.',
              '', 'Данные синтетические; записи внутри одной группы связаны. Часть ручной проверки проводилась при видимых исходных метках.',
              'Сырые предсказания и хеши входов сохранены отдельно.']
    atomic_json(METRICS,result)
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    STATE.unlink()
    print(f'Baseline: F1={b["macro_f1"]:.4f}; ошибок={b["errors"]}')
    print(f'Qwen few-shot: F1={q["macro_f1"]:.4f}; ошибок={q["errors"]}')
    print('Созданы:', ', '.join(str(p.relative_to(ROOT)) for p in (PRED,METRICS,REPORT)))


if __name__ == '__main__':
    main()
