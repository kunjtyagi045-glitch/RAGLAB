"""
Structured logging for RAGLab using structlog.

All modules import get_logger() from here.
In development, output is colorized key=value text.
In production / JSON mode, output is newline-delimited JSON for log aggregators.

NEVER log: passwords, JWT tokens, API keys, or raw document text.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import Any

import structlog


def _configure_structlog(level: str, fmt: str) -> None:
    """Configure structlog once at startup. Idempotent."""

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if fmt == "json":
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            *shared_processors,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Silence noisy third-party loggers
    for noisy in ("uvicorn.access", "sqlalchemy.engine", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@lru_cache(maxsize=1)
def _ensure_configured() -> None:
    """
    Lazy one-time configuration, driven by Settings.
    Wrapped in lru_cache so it runs at most once per process.
    """
    from src.core.config import get_settings

    s = get_settings()
    _configure_structlog(s.logging.level, s.logging.format)


def get_logger(name: str = "raglab") -> structlog.stdlib.BoundLogger:
    """
    Return a bound logger. Call at module level:

        logger = get_logger(__name__)
    """
    _ensure_configured()
    return structlog.get_logger(name)
