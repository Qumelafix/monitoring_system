"""FastAPI-сервис анализа тональности сообщений о брендах.

Запуск из корня репозитория:
    python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000

Документация OpenAPI: /docs (Swagger UI), /redoc, /openapi.json.

Переменные окружения:
    QWEN_PRELOAD=1  — загрузить Qwen при старте, а не при первом запросе.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.model_service import (
    ModelOutputError,
    ModelService,
    ModelUnavailableError,
)
from app.api.schemas import (
    ErrorResponse,
    HealthResponse,
    ModelName,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger("monitoring.api")

API_DESCRIPTION = (
    "Классификация тональности русскоязычного сообщения по отношению к бренду "
    "(Apple, Samsung, Xiaomi, Huawei). Модели: baseline (TF-IDF + LogisticRegression) "
    "и Qwen2.5-1.5B-Instruct в режимах zero-shot / few-shot."
)


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes"}


def create_app(service: Optional[ModelService] = None, preload: bool = True) -> FastAPI:
    """Создаёт приложение. В тестах передаётся подменённый сервис и preload=False."""

    model_service = service or ModelService()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if preload:
            try:
                model_service.preload_baseline()
            except ModelUnavailableError:
                logger.error("baseline is unavailable at startup")
            if _env_flag("QWEN_PRELOAD"):
                try:
                    model_service.preload_qwen()
                except ModelUnavailableError:
                    logger.error("qwen is unavailable at startup")
        yield

    app = FastAPI(
        title="Brand Sentiment Monitoring API",
        version="1.0.0",
        description=API_DESCRIPTION,
        lifespan=lifespan,
    )
    app.state.model_service = model_service

    def get_service(request: Request) -> ModelService:
        return request.app.state.model_service

    @app.exception_handler(ModelUnavailableError)
    async def model_unavailable_handler(request: Request, exc: ModelUnavailableError):
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Модель {exc} недоступна. Попробуйте позже или выберите другую модель."},
        )

    @app.exception_handler(ModelOutputError)
    async def model_output_handler(request: Request, exc: ModelOutputError):
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Модель вернула ответ вне допустимых меток. Повторите запрос."},
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        logger.exception("unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Внутренняя ошибка сервера."},
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["service"],
        summary="Проверка доступности процесса",
    )
    def health(service: ModelService = Depends(get_service)) -> HealthResponse:
        """Лёгкая проверка: не запускает генерацию и не загружает модели."""
        return HealthResponse(status="ok", models=service.status())

    @app.post(
        "/predict",
        response_model=PredictResponse,
        tags=["inference"],
        summary="Определить тональность сообщения",
        responses={
            422: {"description": "Невалидный запрос (пустой текст, неизвестный бренд/модель/режим)"},
            500: {"model": ErrorResponse, "description": "Модель недоступна или вернула некорректный ответ"},
        },
    )
    def predict(
        request: PredictRequest, service: ModelService = Depends(get_service)
    ) -> PredictResponse:
        """Классифицирует одно сообщение выбранной моделью.

        Обработчик синхронный: FastAPI выполняет его в пуле потоков, поэтому
        долгая генерация Qwen не блокирует цикл событий (и /health).
        """
        if request.model is ModelName.BASELINE:
            label, confidence = service.predict_baseline(request.text)
            mode = None
        else:
            label = service.predict_qwen(request.text, request.brand.value, request.mode.value)
            confidence = None
            mode = request.mode

        return PredictResponse(
            brand=request.brand,
            sentiment=label,
            model=request.model,
            mode=mode,
            confidence=confidence,
        )

    return app


def _configure_logging() -> None:
    """Логи сервиса (логгеры monitoring.*) — в stderr; чужие логгеры не трогаем."""
    root = logging.getLogger("monitoring")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())


_configure_logging()
app = create_app()
