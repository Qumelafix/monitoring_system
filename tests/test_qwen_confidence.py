import unittest
from types import SimpleNamespace

import torch

from app.ml.qwen_confidence import (
    predict_with_confidence,
    score_labels,
)


class FakeTokenizer:
    def __init__(self, invalid_prefix=False):
        self.invalid_prefix = invalid_prefix

    def apply_chat_template(self, messages, **kwargs):
        if messages[-1]["role"] != "assistant":
            return {"input_ids": torch.tensor([[10, 11]])}

        label_tokens = {
            "positive": 3,
            "neutral": 4,
            "negative": 5,
        }
        token = label_tokens[messages[-1]["content"]]

        prefix = [9, 11] if self.invalid_prefix else [10, 11]

        return {
            "input_ids": torch.tensor([prefix + [token, 12]])
        }


class FakeModel:
    def __call__(self, input_ids, use_cache=False):
        logits = torch.zeros((1, input_ids.shape[1], 16))

        # Первая позиция ответа: positive > neutral > negative.
        logits[0, 1, 3] = 2.0
        logits[0, 1, 4] = 1.0
        logits[0, 1, 5] = 0.0

        return SimpleNamespace(logits=logits)


class FakeClassifier:
    def __init__(self, invalid_prefix=False):
        self.tokenizer = FakeTokenizer(invalid_prefix)
        self.model = FakeModel()
        self.device = "cpu"

    def predict(self, text, brand, mode):
        # Специально возвращаем не самую высокую оценку:
        # проверяем, что показывается оценка именно ответа модели.
        return "neutral"


class TestQwenConfidence(unittest.TestCase):
    def test_scores_are_normalized(self):
        scores = score_labels(
            FakeClassifier(),
            "Тестовое сообщение",
            "Apple",
            "zero-shot",
        )

        self.assertAlmostEqual(sum(scores.values()), 1.0)
        self.assertGreater(scores["positive"], scores["neutral"])
        self.assertGreater(scores["neutral"], scores["negative"])
        self.assertTrue(all(0 <= value <= 1 for value in scores.values()))

    def test_confidence_belongs_to_generated_label(self):
        label, confidence, scores = predict_with_confidence(
            FakeClassifier(),
            "Тестовое сообщение",
            "Apple",
            "few-shot",
        )

        self.assertEqual(label, "neutral")
        self.assertEqual(confidence, scores["neutral"])
        self.assertGreater(scores["positive"], confidence)

    def test_incompatible_template_is_rejected(self):
        with self.assertRaises(ValueError):
            score_labels(
                FakeClassifier(invalid_prefix=True),
                "Тестовое сообщение",
                "Apple",
                "zero-shot",
            )


if __name__ == "__main__":
    unittest.main()
