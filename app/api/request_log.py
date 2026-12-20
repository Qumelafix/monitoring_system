"""Журнал запросов API в формате JSON Lines (одна запись — одна строка JSON).

Каждый HTTP-запрос пишет событие ``http_request`` (метод, путь, код ответа,
время обработки). Каждый успешный ``/predict`` дополнительно пишет событие
``prediction`` (бренд, модель, режим, метка, уверенность, время инференса).

Текст сообщения по умолчанию НЕ сохраняется: пишутся длина и короткий хеш
SHA-256 (приватность). Полный текст — только при REQUEST_LOG_TEXT=1.

Файл: REQUEST_LOG_PATH (по умолчанию logs/requests.jsonl); пустое значение
отключает запись в файл. Анализ, например:
    pandas.read_json("logs/requests.jsonl", lines=True)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = ROOT / "logs" / "requests.jsonl"

logger = logging.getLogger("monitoring.requests")


class RequestLog:
    """Потокобезопасная запись событий в JSONL-файл."""

    def __init__(self, path: Optional[Path], log_text: bool = False) -> None:
        self.path = path
        self.log_text = log_text
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "RequestLog":
        raw = os.getenv("REQUEST_LOG_PATH")
        if raw is None:
            path: Optional[Path] = DEFAULT_LOG_PATH
        else:
            path = Path(raw) if raw.strip() else None
        log_text = os.getenv("REQUEST_LOG_TEXT", "").strip().lower() in {"1", "true", "yes"}
        return cls(path, log_text)

    def text_fields(self, text: str) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "text_length": len(text),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        }
        if self.log_text:
            fields["text"] = text
        return fields

    def write(self, event: str, **fields: Any) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False)
        logger.info(line)
        if self.path is None:
            return
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            logger.exception("cannot write request log to %s", self.path)
