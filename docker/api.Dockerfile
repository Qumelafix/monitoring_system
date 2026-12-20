# Образ REST API: FastAPI + baseline + Qwen (CPU).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    REQUEST_LOG_PATH=/app/logs/requests.jsonl

WORKDIR /app

# torch для CPU ставится отдельно из индекса PyTorch: сборка по умолчанию тянет CUDA (~2,5 ГБ лишнего).
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 \
 && pip install -r requirements.txt

COPY app ./app
COPY models ./models
COPY docs/qwen_few_shot_examples.json ./docs/qwen_few_shot_examples.json

RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /app/logs /cache/huggingface \
 && chown -R appuser /app/logs /cache
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
