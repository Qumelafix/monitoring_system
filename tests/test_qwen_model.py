import unittest

from app.ml.qwen_model import (
    BRANDS,
    EXAMPLES,
    QwenClassifier,
    build_messages,
)


class TestQwenClassifier(unittest.TestCase):

    def test_zero_shot_prompt(self):
        """Zero-shot не должен содержать примеров ответов."""

        messages = build_messages(
            "Отличный телефон!",
            "Samsung",
            "zero-shot",
        )

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Samsung", messages[1]["content"])

    def test_few_shot_prompt(self):
        """Few-shot должен содержать демонстрационные примеры."""

        messages = build_messages(
            "Отличный телефон!",
            "Samsung",
            "few-shot",
        )

        self.assertEqual(len(messages), 2 + 2 * len(EXAMPLES))

        example_answers = [
            message["content"]
            for message in messages
            if message["role"] == "assistant"
        ]

        self.assertEqual(len(example_answers), len(EXAMPLES))

    def test_empty_text(self):
        """Пустые сообщения должны отклоняться."""

        classifier = QwenClassifier.__new__(QwenClassifier)

        with self.assertRaises(ValueError):
            classifier.predict("   ", "Samsung")

    def test_invalid_brand(self):
        """Неподдерживаемые бренды должны отклоняться."""

        classifier = QwenClassifier.__new__(QwenClassifier)

        with self.assertRaises(ValueError):
            classifier.predict("Хороший телефон", "Unknown")

    def test_invalid_mode(self):
        """Неизвестный режим должен отклоняться."""

        classifier = QwenClassifier.__new__(QwenClassifier)

        with self.assertRaises(ValueError):
            classifier.predict(
                "Хороший телефон",
                "Samsung",
                "invalid-mode",
            )

    def test_supported_brands(self):
        """Проверяем список брендов из задания."""

        self.assertEqual(
            BRANDS,
            ["Apple", "Samsung", "Xiaomi", "Huawei"],
        )


if __name__ == "__main__":
    unittest.main()
