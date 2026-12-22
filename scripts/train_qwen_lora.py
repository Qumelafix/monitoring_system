#!/usr/bin/env python3
"""One-epoch exploratory LoRA training on train_v2; no validation or test access."""
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
import peft
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/train_v2.csv'
OUT = ROOT / 'models/qwen_lora_v2_experiment'
NAME = 'Qwen/Qwen2.5-1.5B-Instruct'
LABELS = {'positive', 'negative', 'neutral'}
SEED = 42


def main():
    if OUT.exists():
        raise FileExistsError(f'Папка уже существует: {OUT}. Переименуйте её перед новым запуском.')
    raw = DATA.read_bytes()
    with DATA.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 840 or len({r['id'] for r in rows}) != 840:
        raise ValueError('Ожидалось 840 записей с уникальными ID.')
    for r in rows:
        if r['split'] != 'train' or r['sentiment'] not in LABELS or not r['text'].strip():
            raise ValueError(f'Некорректная запись: {r["id"]}')
    random.seed(SEED)
    torch.manual_seed(SEED)
    random.shuffle(rows)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'Устройство: {device}; train: {len(rows)}; метки: {dict(Counter(r["sentiment"] for r in rows))}', flush=True)
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16 if device == 'mps' else torch.float32).to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, lora_dropout=0.05, target_modules=['q_proj', 'v_proj']))
    model.train()
    model.print_trainable_parameters()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    losses = []
    for i, row in enumerate(rows, 1):
        prompt = [{'role': 'user', 'content': 'Определи отношение к указанному бренду. Ответь одним словом: positive, neutral или negative.\n' + f'Бренд: {row["brand"]}\nСообщение: {row["text"]}'}]
        prefix = tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt')['input_ids']
        full = tok.apply_chat_template(prompt + [{'role': 'assistant', 'content': row['sentiment']}], tokenize=True, return_dict=True, return_tensors='pt')['input_ids']
        length = prefix.shape[-1]
        if not torch.equal(prefix[0], full[0, :length]) or full.shape[-1] <= length:
            raise ValueError(f'Ошибка формирования ответа: {row["id"]}')
        inputs = full.to(device)
        targets = inputs.clone()
        targets[:, :length] = -100
        loss = model(input_ids=inputs, labels=targets).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f'Некорректный loss на {row["id"]}')
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise RuntimeError(f'Некорректный градиент на {row["id"]}: {name}')
        opt.step()
        opt.zero_grad(set_to_none=True)
        for name, p in model.named_parameters():
            if p.requires_grad and not torch.isfinite(p).all():
                raise RuntimeError(f'Некорректные параметры на {row["id"]}: {name}')
        losses.append(float(loss.item()))
        if i % 20 == 0 or i == 1 or i == len(rows):
            print(f'[{i}/{len(rows)}] средний loss последних {min(20, i)}: {sum(losses[-20:])/len(losses[-20:]):.4f}', flush=True)
    OUT.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(OUT, safe_serialization=True)
    meta = {'model': NAME, 'train_file': str(DATA.relative_to(ROOT)), 'train_sha256': hashlib.sha256(raw).hexdigest(), 'rows': len(rows), 'seed': SEED, 'epochs': 1, 'learning_rate': 1e-4, 'lora_r': 4, 'lora_alpha': 8, 'lora_dropout': 0.05, 'target_modules': ['q_proj', 'v_proj'], 'device': device, 'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__, 'mean_train_loss': sum(losses)/len(losses), 'created_utc': datetime.now(timezone.utc).isoformat(), 'test_used': False}
    (OUT / 'experiment_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Обучение завершено. Адаптер и параметры: {OUT}', flush=True)


if __name__ == '__main__':
    main()
