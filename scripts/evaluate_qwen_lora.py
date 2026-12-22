#!/usr/bin/env python3
"""Повторяемое сравнение Qwen с LoRA и без неё на validation v2."""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / 'data/processed/val_v2.csv'
TRAIN = ROOT / 'data/processed/train_v2.csv'
ADAPTER = ROOT / 'models/qwen_lora_v2_experiment'
OUT_CSV = ROOT / 'data/processed/qwen_lora_reproduced_val_predictions.csv'
OUT_JSON = ROOT / 'docs/qwen_lora_reproduced_val_metrics.json'
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
LABELS = ('negative', 'neutral', 'positive')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def validate():
    rows = read_csv(VAL)
    train = read_csv(TRAIN)
    if len(rows) != 180 or len({r['id'] for r in rows}) != 180:
        raise ValueError('Ожидалось 180 validation записей с уникальными ID')
    if len(train) != 840 or any(r['split'] != 'train' for r in train):
        raise ValueError('Некорректный train')
    if any(r['split'] != 'val' or r['sentiment'] not in LABELS or not r['text'].strip() for r in rows):
        raise ValueError('Некорректная запись validation')
    if {r['group_id'] for r in rows} & {r['group_id'] for r in train}:
        raise ValueError('Обнаружено пересечение групп train/validation')
    weights = ADAPTER / 'adapter_model.safetensors'
    config = ADAPTER / 'adapter_config.json'
    meta = ADAPTER / 'experiment_metadata.json'
    for path in (weights, config, meta):
        if not path.is_file():
            raise FileNotFoundError(f'Отсутствует {path}')
    metadata = json.loads(meta.read_text(encoding='utf-8'))
    if metadata.get('train_sha256') != sha(TRAIN):
        raise ValueError('SHA256 train отличается от сохранённого при обучении; проверьте переносы строк и содержимое')
    return rows, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = p.parse_args()
    rows, metadata = validate()
    print(f'Validation: {len(rows)} сообщений / {len({r["group_id"] for r in rows})} групп; train SHA256 совпадает')
    print('Адаптер найден; test не читается')
    if args.check:
        print('Проверка завершена. Модель не загружалась.')
        return
    for path in (OUT_CSV, OUT_JSON):
        if path.exists():
            raise FileExistsError(f'Результат уже существует: {path}')
    import torch
    import peft
    import transformers
    from peft import PeftModel
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'Устройство: {device}; загружаем Qwen...', flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16 if device == 'mps' else torch.float32).to(device)
    model.eval()
    results = [{k: r[k] for k in ('id', 'group_id', 'brand', 'text', 'sentiment')} for r in rows]
    def run(current, field):
        current.eval()
        for i, (row, result) in enumerate(zip(rows, results), 1):
            messages = [{'role': 'user', 'content': 'Определи отношение к указанному бренду. Ответь одним словом: positive, neutral или negative.\n' + f'Бренд: {row["brand"]}\nСообщение: {row["text"]}'}]
            inputs = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt').to(device)
            with torch.inference_mode():
                output = current.generate(**inputs, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
            prediction = tok.decode(output[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True).strip().lower()
            if prediction not in LABELS:
                raise ValueError(f'Некорректный ответ {row["id"]}: {prediction!r}')
            result[field] = prediction
            if i % 20 == 0 or i == len(rows):
                print(f'{field}: {i}/{len(rows)}', flush=True)
    run(model, 'base_prediction')
    model = PeftModel.from_pretrained(model, ADAPTER)
    run(model, 'lora_prediction')
    truth = [r['sentiment'] for r in results]
    def metrics(key):
        pred = [r[key] for r in results]
        return {'accuracy': accuracy_score(truth, pred), 'macro_precision': precision_score(truth, pred, labels=LABELS, average='macro', zero_division=0), 'macro_recall': recall_score(truth, pred, labels=LABELS, average='macro', zero_division=0), 'macro_f1': f1_score(truth, pred, labels=LABELS, average='macro', zero_division=0), 'errors': sum(a != b for a, b in zip(truth, pred))}
    base_err = {r['id'] for r in results if r['sentiment'] != r['base_prediction']}
    lora_err = {r['id'] for r in results if r['sentiment'] != r['lora_prediction']}
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'validation v2, exploratory', 'rows': len(rows), 'groups': len({r['group_id'] for r in rows}), 'val_sha256': sha(VAL), 'train_sha256': sha(TRAIN), 'adapter_sha256': sha(ADAPTER / 'adapter_model.safetensors'), 'model': MODEL, 'base_model_revision': 'not pinned; local or Hub default', 'device': device, 'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__, 'base': metrics('base_prediction'), 'lora': metrics('lora_prediction'), 'fixed_by_lora': len(base_err - lora_err), 'new_lora_errors': len(lora_err - base_err), 'common_errors': len(base_err & lora_err), 'test_used': False}
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    with OUT_JSON.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Сохранено: {OUT_CSV.relative_to(ROOT)}, {OUT_JSON.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
