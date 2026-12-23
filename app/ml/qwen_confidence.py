"""Относительные оценки трёх допустимых ответов Qwen.

Показатель не калиброван и не является проверенной вероятностью правильности.
Генерация метки остаётся в QwenClassifier.predict; этот модуль её не меняет.
"""
import math

import torch

from app.ml.qwen_model import LABELS, build_messages


def score_labels(classifier, text, brand, mode):
    """Нормализует вероятности полных продолжений с тремя метками.

    Для каждой метки считается сумма логарифмов вероятностей её токенов
    и завершающих токенов chat template. Затем применяется softmax по трём
    вариантам. Различия токенизации и окончания ответа влияют на показатель.
    """
    if not text.strip():
        raise ValueError('Текст сообщения не должен быть пустым.')
    from app.ml.qwen_model import BRANDS
    if brand not in BRANDS or mode not in ('zero-shot', 'few-shot'):
        raise ValueError('Неизвестный бренд или режим.')

    messages = build_messages(text, brand, mode)
    tokenizer = classifier.tokenizer
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors='pt',
    )['input_ids']
    prefix_length = prefix.shape[-1]
    log_scores = []

    with torch.inference_mode():
        for label in LABELS:
            full = tokenizer.apply_chat_template(
                messages + [{'role': 'assistant', 'content': label}],
                tokenize=True, return_dict=True, return_tensors='pt',
            )['input_ids']
            if full.shape[-1] <= prefix_length or not torch.equal(prefix[0], full[0, :prefix_length]):
                raise ValueError('Невозможно сопоставить промпт и вариант ответа в chat template.')
            ids = full.to(classifier.device)
            # Позиция i предсказывает следующий токен i+1.
            output = classifier.model(input_ids=ids, use_cache=False)
            logits = output.logits[0, prefix_length - 1:-1, :].float()
            target_ids = ids[0, prefix_length:]
            token_log_probs = torch.log_softmax(logits, dim=-1)
            score = token_log_probs.gather(1, target_ids.unsqueeze(1)).sum()
            value = float(score.item())
            if not math.isfinite(value):
                raise ValueError('Модель вернула некорректную оценку.')
            log_scores.append(value)

    probabilities = torch.softmax(torch.tensor(log_scores, dtype=torch.float64), dim=0).tolist()
    return {label: float(value) for label, value in zip(LABELS, probabilities)}


def predict_with_confidence(classifier, text, brand, mode='zero-shot'):
    """Возвращает прежнюю сгенерированную метку и оценку именно этой метки."""
    label = classifier.predict(text, brand, mode)
    scores = score_labels(classifier, text, brand, mode)
    return label, scores[label], scores
