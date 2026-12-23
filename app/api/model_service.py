"""Сервис моделей: однократная загрузка baseline и Qwen на процесс.

- Baseline (TF-IDF + LogisticRegression) загружается из зафиксированного
  models/baseline_tfidf_lr.joblib без переобучения.
- Qwen загружается лениво при первом запросе (или при старте, если задано
  QWEN_PRELOAD=1). Перед созданием QwenClassifier глобальный EXAMPLES модуля
  заменяется шестью зафиксированными примерами из
  docs/qwen_few_shot_examples.json в исходном порядке
  (см. docs/ml_integration_contract.md). Промпт и параметры генерации
  не меняются.
- Генерация Qwen сериализуется блокировкой: один экземпляр модели
  не используется параллельно несколькими потоками.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = ROOT / "models" / "baseline_tfidf_lr.joblib"
FEW_SHOT_PATH = ROOT / "docs" / "qwen_few_shot_examples.json"
FEW_SHOT_COUNT = 6

logger = logging.getLogger("monitoring.api.models")


class ModelUnavailableError(RuntimeError):
    """Модель не удалось загрузить; причина пишется в лог, не пользователю."""


class ModelOutputError(RuntimeError):
    """Модель вернула ответ вне допустимых меток."""


def load_few_shot_examples(path: Path = FEW_SHOT_PATH) -> list[tuple[str, str, str]]:
    """Читает зафиксированные few-shot примеры в исходном порядке."""
    items = json.loads(path.read_text(encoding="utf-8"))
    if len(items) != FEW_SHOT_COUNT:
        raise ValueError(
            f"Ожидалось {FEW_SHOT_COUNT} few-shot примеров, найдено {len(items)}"
        )
    return [(item["brand"], item["text"], item["sentiment"]) for item in items]


class ModelService:
    """Держит по одному экземпляру каждой модели на процесс."""

    def __init__(
        self,
        baseline_path: Path = BASELINE_PATH,
        few_shot_path: Path = FEW_SHOT_PATH,
    ) -> None:
        self._baseline_path = baseline_path
        self._few_shot_path = few_shot_path
        self._baseline: Any = None
        self._qwen: Any = None
        self._baseline_error = False
        self._qwen_error = False
        self._load_lock = threading.Lock()
        self._qwen_generate_lock = threading.Lock()
        self.load_counts = {"baseline": 0, "qwen": 0}

    # --- загрузка -----------------------------------------------------

    def _get_baseline(self) -> Any:
        if self._baseline is not None:
            return self._baseline
        with self._load_lock:
            if self._baseline is None:
                try:
                    import joblib

                    # Файл из доверенного репозитория: joblib/pickle небезопасен
                    # для непроверенных источников.
                    self._baseline = joblib.load(self._baseline_path)
                    self._baseline_error = False
                    self.load_counts["baseline"] += 1
                    logger.info("baseline loaded from %s", self._baseline_path.name)
                except Exception as exc:  # noqa: BLE001 - причина только в лог
                    self._baseline_error = True
                    logger.exception("baseline load failed")
                    raise ModelUnavailableError("baseline") from exc
        return self._baseline

    def _get_qwen(self) -> Any:
        if self._qwen is not None:
            return self._qwen
        with self._load_lock:
            if self._qwen is None:
                try:
                    import app.ml.qwen_model as qwen_module

                    qwen_module.EXAMPLES = load_few_shot_examples(self._few_shot_path)
                    self._qwen = qwen_module.QwenClassifier()
                    self._qwen_error = False
                    self.load_counts["qwen"] += 1
                    logger.info("qwen loaded, device=%s", getattr(self._qwen, "device", "?"))
                except Exception as exc:  # noqa: BLE001
                    self._qwen_error = True
                    logger.exception("qwen load failed")
                    raise ModelUnavailableError("qwen") from exc
        return self._qwen

    def preload_baseline(self) -> None:
        self._get_baseline()

    def preload_qwen(self) -> None:
        self._get_qwen()

    # --- состояние ----------------------------------------------------

    @staticmethod
    def _state(instance: Any, failed: bool) -> str:
        if instance is not None:
            return "loaded"
        return "error" if failed else "not_loaded"

    def status(self) -> dict[str, str]:
        return {
            "baseline": self._state(self._baseline, self._baseline_error),
            "qwen": self._state(self._qwen, self._qwen_error),
        }

    # --- инференс -----------------------------------------------------

    def predict_baseline(self, text: str) -> tuple[str, Optional[float]]:
        """Возвращает метку и вероятность предсказанного класса."""
        model = self._get_baseline()
        label = str(model.predict([text])[0])
        confidence: Optional[float] = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([text])[0]
            classes = [str(c) for c in model.classes_]
            confidence = float(probabilities[classes.index(label)])
        return label, confidence

    def predict_qwen_with_confidence(self, text: str, brand: str, mode: str) -> tuple[str, float]:
        """Возвращает сгенерированную метку и некалиброванную оценку Qwen."""
        from app.ml.qwen_confidence import predict_with_confidence

        model = self._get_qwen()
        with self._qwen_generate_lock:
            try:
                label, confidence, _scores = predict_with_confidence(model, text, brand, mode)
                return label, confidence
            except ValueError as exc:
                logger.warning("qwen output or confidence invalid: %s", exc)
                raise ModelOutputError("qwen") from exc

    def predict_qwen(self, text: str, brand: str, mode: str) -> str:
        model = self._get_qwen()
        with self._qwen_generate_lock:
            try:
                return model.predict(text, brand, mode)
            except ValueError as exc:
                # Входные данные уже проверены схемой, значит это нестандартный
                # ответ модели.
                logger.warning("qwen returned unexpected output: %s", exc)
                raise ModelOutputError("qwen") from exc
