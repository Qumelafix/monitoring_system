"""FastAPI-сервис анализа тональности сообщений о брендах.

Запуск из корня репозитория:
    python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000

Документация OpenAPI: /docs (Swagger UI), /redoc, /openapi.json.

Переменные окружения:
    QWEN_PRELOAD=1      — загрузить Qwen при старте, а не при первом запросе.
    REQUEST_LOG_PATH    — файл журнала запросов JSONL (по умолчанию logs/requests.jsonl,
                          пустое значение отключает файл).
    REQUEST_LOG_TEXT=1  — писать в журнал полный текст сообщения (по умолчанию только длину и хеш).
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.api.model_service import (
    ModelOutputError,
    ModelService,
    ModelUnavailableError,
)
from app.api.request_log import RequestLog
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


def create_app(
    service: Optional[ModelService] = None,
    preload: bool = True,
    request_log: Optional[RequestLog] = None,
) -> FastAPI:
    """Создаёт приложение. В тестах передаётся подменённый сервис и preload=False."""

    model_service = service or ModelService()
    journal = request_log or RequestLog.from_env()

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
    app.state.request_log = journal

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        """Журнал каждого запроса: код ответа и время обработки; заголовки X-Request-ID, X-Process-Time-Ms."""
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            journal.write(
                "http_request",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status=status_code,
                duration_ms=duration_ms,
            )
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(duration_ms)
        return response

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
        request: PredictRequest,
        http_request: Request,
        service: ModelService = Depends(get_service),
    ) -> PredictResponse:
        """Классифицирует одно сообщение выбранной моделью.

        Обработчик синхронный: FastAPI выполняет его в пуле потоков, поэтому
        долгая генерация Qwen не блокирует цикл событий (и /health).
        """
        start = time.perf_counter()
        if request.model is ModelName.BASELINE:
            label, confidence = service.predict_baseline(request.text)
            mode = None
        else:
            label, confidence = service.predict_qwen_with_confidence(
                request.text, request.brand.value, request.mode.value
            )
            mode = request.mode
        inference_ms = round((time.perf_counter() - start) * 1000, 2)

        journal.write(
            "prediction",
            request_id=getattr(http_request.state, "request_id", None),
            brand=request.brand.value,
            model=request.model.value,
            mode=mode.value if mode else None,
            sentiment=label,
            confidence=confidence,
            inference_ms=inference_ms,
            **journal.text_fields(request.text),
        )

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
