#!/usr/bin/env python3
"""Описательное сравнение сохранённых моделей на дополнительной выборке."""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/brand_sentiment_independent_eval.csv'
TRAINSET = ROOT / 'data/processed/brand_sentiment_v2.csv'
BASELINE = ROOT / 'models/baseline_tfidf_lr.joblib'
ADAPTER = ROOT / 'models/qwen_lora_v2_experiment'
EXAMPLES = ROOT / 'docs/qwen_few_shot_examples.json'
OUTPUT = ROOT / 'data/processed/additional_eval_predictions.csv'
METRICS = ROOT / 'docs/additional_eval_metrics.json'
LABELS = ('negative', 'neutral', 'positive')
BRANDS = ('Apple', 'Samsung', 'Xiaomi', 'Huawei')
EXAMPLE_IDS = ('S002_V0', 'S028_V0', 'S013_V0', 'S022_V0', 'S016_V0', 'S034_V0')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_inputs():
    for path in (DATA, TRAINSET, BASELINE, EXAMPLES, ADAPTER / 'adapter_model.safetensors', ADAPTER / 'adapter_config.json'):
        if not path.is_file():
            raise FileNotFoundError(f'Не найден: {path}')
    rows = read(DATA)
    if len(rows) != 48 or len({r['id'] for r in rows}) != 48:
        raise ValueError('Ожидалось 48 сообщений с уникальными ID')
    if any(r['sentiment'] not in LABELS or r['brand'] not in BRANDS or not r['text'].strip() for r in rows):
        raise ValueError('Проверьте метки, бренды и тексты')
    existing = {r['text'].strip().casefold() for r in read(TRAINSET)}
    if any(r['text'].strip().casefold() in existing for r in rows):
        raise ValueError('Найдено точное совпадение с датасетом v2')
    examples = json.loads(EXAMPLES.read_text(encoding='utf-8'))
    if tuple(x['id'] for x in examples) != EXAMPLE_IDS:
        raise ValueError('Список few-shot примеров не совпадает с зафиксированным')
    return rows, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    rows, examples = load_inputs()
    print(f'Дополнительная выборка: {len(rows)} строк; совпадений текста с v2: 0')
    print('Все пять режимов зафиксированы заранее; train/val/test не меняются')
    if args.check:
        print('Проверка завершена. Модели не загружались.')
        return
    for p in (OUTPUT, METRICS):
        if p.exists():
            raise FileExistsError(f'Результат уже существует: {p}')
    import joblib
    import torch
    import peft
    import transformers
    from peft import PeftModel
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    sys.path.insert(0, str(ROOT))
    import app.ml.qwen_model as qwen
    qwen.EXAMPLES = [(x['brand'], x['text'], x['sentiment']) for x in examples]
    results = [{k: r[k] for k in ('id', 'brand', 'text', 'sentiment')} for r in rows]
    baseline = joblib.load(BASELINE)  # Only load trusted project artifacts.
    for result, pred in zip(results, baseline.predict([r['text'] for r in rows])):
        if pred not in LABELS:
            raise ValueError(f'Неизвестный ответ baseline: {pred}')
        result['baseline'] = pred
    model = qwen.QwenClassifier()
    for mode_name, field in (('zero-shot', 'qwen_zero_shot'), ('few-shot', 'qwen_few_shot')):
        for i, (row, result) in enumerate(zip(rows, results), 1):
            answer = model.predict(row['text'], row['brand'], mode_name)
            if answer not in LABELS:
                raise ValueError(f'Неизвестный ответ {row["id"]}: {answer!r}')
            result[field] = answer
            if i % 12 == 0:
                print(f'{field}: {i}/{len(rows)}', flush=True)
    def run_same_prompt(current, field):
        current.eval()
        for i, (row, result) in enumerate(zip(rows, results), 1):
            messages = [{'role': 'user', 'content': 'Определи отношение к указанному бренду. Ответь одним словом: positive, neutral или negative.\n' + f'Бренд: {row["brand"]}\nСообщение: {row["text"]}'}]
            inputs = model.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(model.device)
            with torch.inference_mode():
                output = current.generate(**inputs, max_new_tokens=12, do_sample=False, pad_token_id=model.tokenizer.eos_token_id)
            answer = model.tokenizer.decode(output[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True).strip().lower()
            if answer not in LABELS:
                raise ValueError(f'Неизвестный ответ {row["id"]}: {answer!r}')
            result[field] = answer
            if i % 12 == 0:
                print(f'{field}: {i}/{len(rows)}', flush=True)
    run_same_prompt(model.model, 'qwen_same_prompt')
    adapted = PeftModel.from_pretrained(model.model, ADAPTER)
    run_same_prompt(adapted, 'qwen_lora')
    truth = [r['sentiment'] for r in results]
    def calc(field):
        pred = [r[field] for r in results]
        return {'accuracy': accuracy_score(truth, pred), 'macro_precision': precision_score(truth, pred, labels=LABELS, average='macro', zero_division=0), 'macro_recall': recall_score(truth, pred, labels=LABELS, average='macro', zero_division=0), 'macro_f1': f1_score(truth, pred, labels=LABELS, average='macro', zero_division=0), 'errors': sum(a != b for a,b in zip(truth, pred))}
    fields = ('baseline', 'qwen_zero_shot', 'qwen_few_shot', 'qwen_same_prompt', 'qwen_lora')
    be = {r['id'] for r in results if r['sentiment'] != r['qwen_same_prompt']}
    le = {r['id'] for r in results if r['sentiment'] != r['qwen_lora']}
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'дополнительная синтетическая выборка; описательная оценка', 'rows': len(rows), 'dataset_sha256': sha(DATA), 'baseline_sha256': sha(BASELINE), 'adapter_sha256': sha(ADAPTER / 'adapter_model.safetensors'), 'examples_sha256': sha(EXAMPLES), 'model': qwen.MODEL_NAME, 'model_revision': 'не зафиксирована', 'device': str(model.device), 'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__, 'metrics': {f: calc(f) for f in fields}, 'paired_comparison': {'fixed_by_lora': len(be-le), 'new_lora_errors': len(le-be), 'common_errors': len(be & le)}, 'limitations': ['Синтетические тексты созданы после просмотра предыдущих ошибок; оценка не является строго независимой.', 'Предлагаемые метки были видны при проверке человеком.', 'Малая выборка из 48 сообщений; не репрезентирует реальные соцсети.']}
    with OUTPUT.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys()); writer.writeheader(); writer.writerows(results)
    with METRICS.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2); f.write('\n')
    for field in fields:
        print(f'{field}: Macro F1={report["metrics"][field]["macro_f1"]:.4f}; ошибок={report["metrics"][field]["errors"]}')
    print('Парное сравнение:', report['paired_comparison'])
    print(f'Сохранено: {OUTPUT.relative_to(ROOT)}, {METRICS.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
