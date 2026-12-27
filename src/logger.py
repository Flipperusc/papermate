"""Logging helpers for PaperMate."""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
from pathlib import Path

from filelock import FileLock, Timeout

from config import LOG_DIR, settings

_HANDLER_LOCK = threading.Lock()


SECRET_ENV_NAMES = (
    "DEEPSEEK_API_KEY",
    "EMBEDDING_API_KEY",
    "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "VLM_API_KEY",
    "MINERU_API_TOKEN",
    "MINERU_TOKEN",
    "ZHIPU_API_KEY",
    "ZHIPUAI_API_KEY",
    "BIGMODEL_API_KEY",
    "PAPERMATE_APP_PASSWORD",
    "PAPERMATE_ADMIN_PASSWORD",
    "PAPERMATE_REGISTRATION_CODE",
)
SECRET_PATTERN = re.compile(r"(?i)\b(api[_-]?key|token|authorization|password)\b\s*[:=]\s*['\"]?[^'\"\s,;]+")


class RedactingFormatter(logging.Formatter):
    """Formatter that redacts known secrets from the final log line."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return redact_secrets(rendered)


def redact_secrets(text: str) -> str:
    """Remove API keys and tokens from log text."""
    redacted = text
    for name in SECRET_ENV_NAMES:
        secret = os.getenv(name, "")
        if len(secret) >= 4:
            redacted = redacted.replace(secret, "[REDACTED]")
    redacted = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [REDACTED]", redacted)
    redacted = re.sub(r"(?i)(https?://)[^/\s?#@]+@", r"\1[REDACTED]@", redacted)
    redacted = re.sub(r"(?i)(https?://[^\s?#]+)[?#]\S+", r"\1?[REDACTED]", redacted)
    return SECRET_PATTERN.sub(lambda match: f"{match.group(1)}=[REDACTED]", redacted)


class BoundedFileHandler(logging.Handler):
    """Rotate under the same process lock in web and worker. Close files before each rename."""

    def __init__(self, path: Path, max_bytes: int, backups: int):
        super().__init__()
        self.path = path
        self.max_bytes = max_bytes
        self.backups = backups
        self._file_lock = FileLock(str(path) + ".lock", timeout=2)
        self._reported = False

    def _rotate(self) -> None:
        for number in range(self.backups, 0, -1):
            source = self.path if number == 1 else self.path.with_name(f"{self.path.name}.{number - 1}")
            if source.is_file():
                os.replace(source, self.path.with_name(f"{self.path.name}.{number}"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            data = (self.format(record) + "\n").encode("utf-8", errors="replace")
            if len(data) > min(65536, self.max_bytes):
                data = (
                    data[: min(65536, self.max_bytes) - 16].decode("utf-8", errors="ignore").encode()
                    + b" [truncated]\n"
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._file_lock:
                if self.path.exists() and self.path.stat().st_size + len(data) > self.max_bytes:
                    self._rotate()
                with self.path.open("ab") as output:
                    output.write(data)
            self._reported = False
        except (Timeout, OSError):
            # Logging must not abort a transaction or expose an unformatted record.
            if not self._reported:
                self._reported = True
                print(
                    "PaperMate log unavailable. Check directory permissions and disk space.", file=sys.stderr
                )


def get_logger(name: str) -> logging.Logger:
    """Use bounded file logs and redact both destinations, even on concurrent startup."""
    logger = logging.getLogger(name)
    with _HANDLER_LOCK:
        level = getattr(logging, settings.log_level.upper(), logging.INFO)
        logger.setLevel(level if isinstance(level, int) else logging.INFO)
        logger.propagate = False
        if not has_papermate_handler(logger, "file"):
            file_handler = BoundedFileHandler(
                Path(LOG_DIR) / "app.log", settings.log_max_mb * 1024**2, settings.log_backups
            )
            file_handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
            file_handler._papermate_handler = "file"  # type: ignore[attr-defined]
            logger.addHandler(file_handler)

        if not has_papermate_handler(logger, "console"):
            console_handler = logging.StreamHandler(sys.stderr)
            console_handler.setFormatter(RedactingFormatter("%(levelname)s [%(name)s] %(message)s"))
            console_handler._papermate_handler = "console"  # type: ignore[attr-defined]
            logger.addHandler(console_handler)
    return logger


def has_papermate_handler(logger: logging.Logger, handler_type: str) -> bool:
    """Return whether a logger already has a PaperMate handler of this type."""
    return any(getattr(handler, "_papermate_handler", None) == handler_type for handler in logger.handlers)
