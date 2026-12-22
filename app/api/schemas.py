"""Pydantic-схемы REST API анализа тональности.

Контракт согласован с docs/ml_integration_contract.md: поля text, brand,
model, mode; метки positive / neutral / negative.
"""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_TEXT_LENGTH = 2000


class Brand(str, Enum):
    APPLE = "Apple"
    SAMSUNG = "Samsung"
    XIAOMI = "Xiaomi"
    HUAWEI = "Huawei"


class ModelName(str, Enum):
    BASELINE = "baseline"
    QWEN = "qwen"


class Mode(str, Enum):
    ZERO_SHOT = "zero-shot"
    FEW_SHOT = "few-shot"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class PredictRequest(BaseModel):
    """Запрос на классификацию одного сообщения."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "text": "Часы Huawei держат заряд целую неделю!",
                    "brand": "Huawei",
                    "model": "qwen",
                    "mode": "few-shot",
                },
                {
                    "text": "Очень довольна наушниками Samsung!",
                    "brand": "Samsung",
                    "model": "baseline",
                },
            ]
        },
    )

    text: str = Field(
        ...,
        description="Русскоязычный текст сообщения (непустой).",
        max_length=MAX_TEXT_LENGTH,
    )
    brand: Brand = Field(..., description="Целевой бренд.")
    model: ModelName = Field(..., description="Классификатор: baseline или qwen.")
    mode: Optional[Mode] = Field(
        None,
        description="Режим Qwen: zero-shot или few-shot. Обязателен для qwen, для baseline не передаётся.",
    )

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Текст сообщения не должен быть пустым.")
        return stripped

    @model_validator(mode="after")
    def mode_matches_model(self) -> "PredictRequest":
        if self.model is ModelName.QWEN and self.mode is None:
            raise ValueError("Для модели qwen укажите режим mode: zero-shot или few-shot.")
        if self.model is ModelName.BASELINE and self.mode is not None:
            raise ValueError("Параметр mode применим только к модели qwen.")
        return self


class PredictResponse(BaseModel):
    """Результат классификации."""

    brand: Brand
    sentiment: Sentiment
    model: ModelName
    mode: Optional[Mode] = None
    confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description=(
            "Для baseline: вероятность класса по LogisticRegression. "
            "Для Qwen: некалиброванная относительная оценка ответа среди трёх меток; "
            "она не является проверенной вероятностью правильности."
        ),
    )


class HealthResponse(BaseModel):
    status: str = Field(..., description="ok — процесс API работает.")
    models: dict[str, str] = Field(
        ..., description="Состояние моделей: loaded / not_loaded / error."
    )


class ErrorResponse(BaseModel):
    detail: str
