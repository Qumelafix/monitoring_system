import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
BRANDS = ["Apple", "Samsung", "Xiaomi", "Huawei"]
LABELS = ["positive", "neutral", "negative"]

# Временные демонстрационные примеры для Few-shot.
# Позже заменим их примерами из обучающей выборки.
EXAMPLES = [
    ("Apple", "Очень довольна качеством фотографий на iPhone!", "positive"),
    ("Huawei", "Huawei представила новую линейку устройств.", "neutral"),
    ("Xiaomi", "Телефон Xiaomi постоянно тормозит. Ужасно.", "negative"),
    ("Samsung", "Экран Samsung яркий, пользоваться приятно.", "positive"),
    ("Apple", "Apple обновила список доступных аксессуаров.", "neutral"),
    ("Huawei", "Часы Huawei перестали заряжаться через неделю.", "negative"),
]


def build_messages(text, brand, mode):
    """Формирует запрос к модели для выбранного режима."""

    system_prompt = (
        "Ты анализируешь тональность сообщений социальных сетей. "
        "Определи отношение автора именно к указанному бренду. "
        "positive — явно положительная оценка; "
        "negative — явно отрицательная оценка; "
        "neutral — нет выраженной оценки или это информационное сообщение. "
        "Учитывай контекст, отрицания и сарказм. "
        "Если упоминаются другие бренды, оценивай только целевой. "
        "Ответь строго одним словом: positive, neutral или negative."
    )

    messages = [{"role": "system", "content": system_prompt}]

    if mode == "few-shot":
        for example_brand, example_text, label in EXAMPLES:
            messages.append({
                "role": "user",
                "content": (
                    f"Бренд: {example_brand}\n"
                    f"Сообщение: {example_text}"
                ),
            })
            messages.append({
                "role": "assistant",
                "content": label,
            })

    messages.append({
        "role": "user",
        "content": f"Бренд: {brand}\nСообщение: {text}",
    })

    return messages


class QwenClassifier:
    def __init__(self):
        self.device = (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

        print(f"Используемое устройство: {self.device}")
        print("Загружаем Qwen...")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
            dtype=torch.float16 if self.device == "mps"
            else torch.float32,
        ).to(self.device)

        self.model.eval()
        print("Модель успешно загружена!")

    def predict(self, text, brand, mode="zero-shot"):
        """Возвращает предсказанную тональность сообщения."""

        if not text.strip():
            raise ValueError("Текст сообщения не должен быть пустым.")

        if brand not in BRANDS:
            raise ValueError("Неизвестный бренд.")

        if mode not in ("zero-shot", "few-shot"):
            raise ValueError("Неизвестный режим.")

        messages = build_messages(text, brand, mode)

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        input_length = inputs["input_ids"].shape[-1]

        answer = self.tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        ).strip().lower()

        if answer not in LABELS:
            raise ValueError(f"Неожиданный ответ модели: {answer!r}")

        return answer


if __name__ == "__main__":
    classifier = QwenClassifier()

    while True:
        print("\n--- Анализ тональности ---")
        brand = input("Бренд (Apple/Samsung/Xiaomi/Huawei или exit): ").strip()

        if brand.lower() == "exit":
            print("Программа завершена.")
            break

        if brand not in BRANDS:
            print("Укажи один из четырёх поддерживаемых брендов.")
            continue

        text = input("Сообщение: ").strip()
        mode = input("Режим (zero-shot/few-shot): ").strip().lower()

        try:
            result = classifier.predict(text, brand, mode)
            print(f"\nРезультат: {result}")
        except ValueError as error:
            print(f"Ошибка: {error}")
