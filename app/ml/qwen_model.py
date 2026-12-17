import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Название модели на Hugging Face
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Выбираем графический процессор MacBook
device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Используемое устройство: {device}")
print("Загружаем Qwen...")

# Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Загружаем модель
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16 if device == "mps" else torch.float32,
)

model = model.to(device)
model.eval()

print("Модель успешно загружена!")

# Тестовое сообщение
text = "Купил Samsung, но телефон постоянно зависает. Очень разочарован."

# Инструкция для модели
messages = [
    {
        "role": "system",
        "content": (
            "Определи тональность сообщения по отношению к бренду. "
            "Ответь строго одним словом: "
            "positive, neutral или negative."
        ),
    },
    {
        "role": "user",
        "content": text,
    },
]

# Преобразуем сообщения в формат Qwen
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
).to(device)

# Получаем предсказание
with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=10,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

# Декодируем только сгенерированный ответ
answer = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[-1]:],
    skip_special_tokens=True,
).strip()

print(f"\nСообщение: {text}")
print(f"Предсказанная тональность: {answer}")
